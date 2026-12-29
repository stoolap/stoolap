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

use super::*;

/// The positions of one table's columns that a `*` shows, those before its
/// hidden column and those after it
pub(super) type Shown = std::iter::Chain<std::ops::Range<usize>, std::ops::Range<usize>>;

/// One scope of a chain: the tables it reads, each by the name that
/// qualifies it and the position of its first column, and their columns
/// in that order; a join's statement scope holds its two sides
#[derive(Debug)]
pub(super) struct ScopeTable {
    /// None for a source without a name, which no qualifier names
    pub(super) tables: SmallVec<[(Option<SmartString>, usize); 2]>,
    /// The names its programs compile against
    pub(super) columns: CompactArc<Vec<String>>,
    /// Each column's own name, lowercase, as a bare reference names it
    pub(super) lower: CompactArc<Vec<String>>,
    pub(super) types: Vec<DataType>,
    /// The first columns, which a bare name may bind; past them a column is
    /// read only through its table's name
    pub(super) bare: usize,
    /// The columns a NATURAL or USING join merges, each a left side's column,
    /// the right side's it is one column with under a bare name, and the one
    /// of them the merged column reads, by [`merged_slot`]
    pub(super) merged: SmallVec<[(usize, usize, usize); 1]>,
    /// Each stored table's first column and the column its rowid reads,
    /// None for a table without a primary key whose rows carry no row id
    rowids: SmallVec<[(usize, Option<usize>); 2]>,
    /// The hidden columns of its stored tables, read by name alone
    hidden: SmallVec<[usize; 1]>,
    /// The hidden slot that RETURNING cannot read from the row it writes
    returning_hidden: Option<usize>,
    pub(super) row_aliases: RowAliases,
}

impl ScopeTable {
    /// The scope of the stored table `schema`, whose rowid it reads: its
    /// primary key, else, when `slot`, a column past its own its rows carry;
    /// refused for a table an older build let a column of that name
    pub(super) fn of_table(
        name: impl Into<Option<SmartString>>,
        schema: &Schema,
        slot: bool,
    ) -> Result<Self> {
        let mut scope = Self::of(name, schema);
        if !scope.rowids.is_empty() {
            schema.check_column_names()?;
        }
        match schema.rowid_column() {
            Some(key) => scope.rowids.push((0, Some(key))),
            None if slot => {
                let at = scope.columns.len();
                let with_slot = |names: &[String]| {
                    let names = names.iter().cloned().chain([ROWID_SLOT.to_string()]);
                    CompactArc::new(names.collect::<Vec<_>>())
                };
                scope.columns = with_slot(&scope.columns);
                scope.lower = with_slot(&scope.lower);
                scope.types.push(DataType::Integer);
                scope.bare += 1;
                scope.rowids.push((0, Some(at)));
            }
            None => scope.rowids.push((0, None)),
        }
        Ok(scope)
    }

    pub(super) fn for_returning(mut self) -> Self {
        self.returning_hidden = self.hidden.first().copied();
        self
    }

    /// Whether column `at` is a row id slot, which no `*` shows
    pub(super) fn is_slot(&self, at: usize) -> bool {
        self.lower[at] == ROWID_SLOT
    }

    /// The columns of `range`, one table's, that a `*` shows: all but its
    /// row id slot and its hidden column
    pub(super) fn shown(&self, range: std::ops::Range<usize>) -> Shown {
        let std::ops::Range { start, mut end } = range;
        if end > start && self.is_slot(end - 1) {
            end -= 1;
        }
        // A table hides one column at most
        let hidden = (self.hidden.iter().copied()).find(|at| (start..end).contains(at));
        match hidden {
            Some(at) => (start..at).chain(at + 1..end),
            None => (start..end).chain(end..end),
        }
    }

    /// Whether the scope's first table is read with its row id slot
    pub(super) fn widens(&self) -> bool {
        matches!(self.rowids.first(), Some(&(_, Some(at))) if self.is_slot(at))
    }

    pub(super) fn of(name: impl Into<Option<SmartString>>, schema: &Schema) -> Self {
        // A column a join's run names under its table is read by its own name
        let lower = schema.column_names_lower_arc();
        let lower = match lower.iter().any(|c| c.contains(QUALIFIER_SEP)) {
            true => CompactArc::new(lower.iter().map(|c| bare_name(c).to_string()).collect()),
            false => lower,
        };
        // A derived table's rowid is each output column of that name
        let rowids = (lower.iter().enumerate())
            .filter(|(_, c)| is_rowid_name(c))
            .map(|(at, _)| (0, Some(at)))
            .collect();
        Self {
            tables: smallvec::smallvec![(name.into(), 0)],
            columns: schema.column_names_arc(),
            lower,
            types: schema.columns.iter().map(|c| c.data_type).collect(),
            bare: schema.columns.len(),
            merged: SmallVec::new(),
            rowids,
            hidden: (schema.columns.iter().enumerate())
                .filter(|(_, c)| c.hidden)
                .map(|(at, _)| at)
                .collect(),
            returning_hidden: None,
            row_aliases: RowAliases::default(),
        }
    }

    /// The scope of a join of `left` and `right`: their tables side by side,
    /// the right's columns after the left's
    pub(super) fn beside(left: Self, right: Self) -> Self {
        debug_assert!(left.row_aliases.is_empty() && right.row_aliases.is_empty());
        let offset = left.columns.len();
        let mut tables = left.tables;
        tables.extend(
            right
                .tables
                .into_iter()
                .map(|(name, at)| (name, at + offset)),
        );
        let joined = |left: &[String], right: &[String]| {
            CompactArc::new(left.iter().chain(right).cloned().collect::<Vec<_>>())
        };
        let mut merged = left.merged;
        merged.extend(
            right
                .merged
                .iter()
                .map(|(left, right, slot)| (left + offset, right + offset, slot + offset)),
        );
        let mut rowids = left.rowids;
        rowids.extend(
            right
                .rowids
                .iter()
                .map(|(start, at)| (start + offset, at.map(|at| at + offset))),
        );
        let mut hidden = left.hidden;
        hidden.extend(right.hidden.iter().map(|at| at + offset));
        Self {
            tables,
            columns: joined(&left.columns, &right.columns),
            lower: joined(&left.lower, &right.lower),
            types: left.types.into_iter().chain(right.types).collect(),
            bare: offset + right.lower.len(),
            merged,
            rowids,
            hidden,
            returning_hidden: None,
            row_aliases: RowAliases::default(),
        }
    }

    /// The scope of `join` of `left` and `right`, each name its USING list or
    /// a NATURAL join merges one column: the column the left side's bare name
    /// reads with the right side's, a side that is a join reading its own
    /// merge. A full join's merged columns follow the sides' under no table
    pub(super) fn joined(join: &JoinTableSource, left: Self, right: Self) -> Self {
        let (left_names, right_names) = (&left.lower[..left.bare], &right.lower[..right.bare]);
        let natural = join.join_type.to_uppercase().contains("NATURAL");
        let names = join
            .using_columns
            .iter()
            .map(|c| c.value_lower.as_str())
            .chain(left_names.iter().map(String::as_str).filter(|_| natural));
        let width = left.lower.len() + right.lower.len();
        let mut merged: SmallVec<[(usize, usize, usize); 1]> = SmallVec::new();
        for name in names {
            // A NATURAL join merges no hidden column
            let at = |side: &Self, names: &[String]| {
                let at = names.iter().position(|c| c == name)?;
                (!natural || !side.hidden.contains(&at)).then_some(at)
            };
            if let (Some(l), Some(r)) = (at(&left, left_names), at(&right, right_names)) {
                let (l, r) = (left.merged_at(l), left.lower.len() + right.merged_at(r));
                if !merged
                    .iter()
                    .any(|&(left, right, _)| (left, right) == (l, r))
                {
                    let past = width + merged.iter().filter(|m| m.2 >= width).count();
                    merged.push((l, r, merged_slot(&join.join_type, l, r, past)));
                }
            }
        }
        let mut scope = Self::beside(left, right);
        scope.merged.extend(merged);
        scope.with_merged_columns(width);
        scope
    }

    /// This scope with a column after its first `width` for each pair whose
    /// merged column reads there, under the pair's left column's name and
    /// the type its two columns share
    fn with_merged_columns(&mut self, width: usize) {
        let pairs: SmallVec<[(usize, usize); 1]> = (self.merged.iter())
            .filter(|m| m.2 >= width)
            .map(|&(l, r, _)| (l, r))
            .collect();
        if pairs.is_empty() {
            return;
        }
        let appended = |names: &[String]| {
            let past = pairs.iter().map(|&(l, _)| names[l].clone());
            CompactArc::new(names.iter().cloned().chain(past).collect::<Vec<_>>())
        };
        self.tables.push((None, width));
        self.columns = appended(&self.columns);
        self.lower = appended(&self.lower);
        for &(l, r) in &pairs {
            let shared = self.types[l] == self.types[r];
            self.types.push(if shared {
                self.types[l]
            } else {
                DataType::Null
            });
        }
        self.bare = self.lower.len();
    }

    /// The merged names in `aliases` have identities after the row's columns
    /// but read their source slots.
    pub(super) fn with_aliases(
        &self,
        aliases: SmallVec<[usize; 1]>,
        merged: SmallVec<[(usize, usize, usize); 1]>,
    ) -> Self {
        let copied = |names: &[String]| {
            let past = aliases.iter().map(|&at| names[at].clone());
            CompactArc::new(names.iter().cloned().chain(past).collect::<Vec<_>>())
        };
        let mut tables = self.tables.clone();
        tables.push((None, self.lower.len()));
        Self {
            tables,
            columns: copied(&self.columns),
            lower: copied(&self.lower),
            types: (self.types.iter().copied())
                .chain(aliases.iter().map(|&at| self.types[at]))
                .collect(),
            bare: self.lower.len() + aliases.len(),
            merged,
            rowids: self.rowids.clone(),
            hidden: self.hidden.clone(),
            returning_hidden: self.returning_hidden,
            row_aliases: RowAliases::new(self.lower.len(), aliases),
        }
    }

    /// The scope of the FROM entry `side`, its tables `leaves` in turn and
    /// each join among them merging columns as [`Self::joined`] does
    fn of_side(
        side: &Expression,
        leaves: &mut impl Iterator<Item = Result<Self>>,
    ) -> Result<Option<Self>> {
        match side {
            Expression::JoinSource(join) => {
                let Some(left) = Self::of_side(&join.left, leaves)? else {
                    return Ok(None);
                };
                let Some(right) = Self::of_side(&join.right, leaves)? else {
                    return Ok(None);
                };
                let width = left.lower.len() + right.lower.len();
                let scope = Self::joined(join, left, right);
                // Its merged columns are a leaf of their own, which it lays out
                if scope.lower.len() > width && leaves.next().transpose()?.is_none() {
                    return Ok(None);
                }
                Ok(Some(scope))
            }
            _ => leaves.next().transpose(),
        }
    }

    /// This scope read by position, each column under a name no column can
    /// have: a name two of its tables share binds the one its qualifier
    /// names, never the first, and no name a table chose binds it elsewhere
    pub(super) fn by_position(&self) -> Self {
        let width = self.lower.len();
        Self {
            tables: self.tables.clone(),
            columns: CompactArc::new((0..width).map(|i| format!("{RESOLVED}#{i}")).collect()),
            lower: CompactArc::clone(&self.lower),
            types: self.types.clone(),
            bare: self.bare,
            merged: self.merged.clone(),
            rowids: self.rowids.clone(),
            hidden: self.hidden.clone(),
            returning_hidden: self.returning_hidden,
            row_aliases: self.row_aliases.clone(),
        }
    }

    /// This scope with the projected row its keys read after its columns,
    /// under a table no qualifier names: each output column by the SELECT
    /// alias `items` gives it, or by a name no reference can spell
    pub(super) fn with_items(&self, items: &[Option<SmartString>]) -> Self {
        debug_assert_eq!(self.bare, self.lower.len());
        let names = || {
            items.iter().enumerate().map(|(at, name)| match name {
                Some(name) => name.to_string(),
                None => format!("{RESOLVED}#item{at}"),
            })
        };
        let mut tables = self.tables.clone();
        tables.push((None, self.lower.len()));
        Self {
            tables,
            columns: CompactArc::new(self.columns.iter().cloned().chain(names()).collect()),
            lower: CompactArc::new(self.lower.iter().cloned().chain(names()).collect()),
            types: self
                .types
                .iter()
                .copied()
                .chain(items.iter().map(|_| DataType::Null))
                .collect(),
            bare: self.lower.len() + items.len(),
            merged: self.merged.clone(),
            rowids: self.rowids.clone(),
            hidden: self.hidden.clone(),
            returning_hidden: self.returning_hidden,
            row_aliases: self.row_aliases.clone(),
        }
    }

    /// Whether more than one of its tables has a column named `name`
    pub(super) fn shared(&self, name: &str) -> bool {
        let mut tables = self.tables.iter().enumerate().filter(|(at, _)| {
            let (_, range) = self.table(self.tables[*at].1);
            self.lower[range].iter().any(|c| c == name)
        });
        tables.next().is_some() && tables.next().is_some()
    }

    /// Column `at` as a reference spells it: qualified by its table when
    /// the scope has more than one
    pub(super) fn spelled(&self, at: usize) -> String {
        let table = self.tables.iter().rev().find(|(_, start)| *start <= at);
        match table {
            Some((Some(table), _)) if self.tables.len() > 1 => {
                format!("{table}.{}", self.lower[at])
            }
            _ => self.lower[at].clone(),
        }
    }

    /// The scope of a block without FROM: no columns, and no name a
    /// qualifier could find, so every name reads an enclosing scope
    pub(super) fn unnamed() -> Self {
        Self {
            tables: SmallVec::new(),
            columns: CompactArc::new(Vec::new()),
            lower: CompactArc::new(Vec::new()),
            types: Vec::new(),
            bare: 0,
            merged: SmallVec::new(),
            rowids: SmallVec::new(),
            hidden: SmallVec::new(),
            returning_hidden: None,
            row_aliases: RowAliases::default(),
        }
    }

    /// The joined row a join path lays out as `columns` from its `leaves`,
    /// the first `sides.0` of them read as its left side's `sides.1` columns:
    /// the one split, in leaf order, where each column spells its leaf's
    /// name, a dot and its own name, and a leaf has its known names and width.
    /// Read by position as `joined`'s are; None when no split or several fit
    pub(super) fn of_join_columns(
        columns: &[String],
        leaves: &[JoinLeaf],
        sides: (usize, usize),
    ) -> Option<Self> {
        let (n, m) = (columns.len(), leaves.len());
        if m < 2 || sides.0 == 0 || sides.0 >= m || sides.1 > n {
            return None;
        }
        let spelled: Vec<String> = columns.iter().map(|c| c.to_lowercase()).collect();
        // The own name column `at` spells as the `offset`-th of `leaf`
        let own = |leaf: &JoinLeaf, offset: usize, at: usize| -> Option<&str> {
            let name = match &leaf.name {
                Some(table) => spelled[at]
                    .strip_prefix(table.as_str())?
                    .strip_prefix(QUALIFIER_SEP)?,
                None => Some(spelled[at].as_str()).filter(|c| !c.contains(QUALIFIER_SEP))?,
            };
            match &leaf.columns {
                Some(names) => names.get(offset).filter(|n| n.to_lowercase() == name)?,
                None => &spelled[at],
            };
            Some(name)
        };
        // How many splits give the first `e` columns to the first `i` leaves,
        // 2 for several, and where the last of them starts
        let mut ways = vec![vec![0u8; n + 1]; m + 1];
        let mut starts = vec![vec![0usize; n + 1]; m + 1];
        ways[0][0] = 1;
        for (i, leaf) in leaves.iter().enumerate() {
            // The right side starts where the left side's columns, as read, end
            if i == sides.0 {
                for (end, reached) in ways[i].iter_mut().enumerate() {
                    if end != sides.1 {
                        *reached = 0;
                    }
                }
            }
            for start in 0..n {
                let reached = ways[i][start];
                if reached == 0 {
                    continue;
                }
                let width = leaf.width;
                let mut end = start;
                while end < n && width.is_none_or(|w| end - start < w) {
                    if own(leaf, end - start, end).is_none() {
                        break;
                    }
                    end += 1;
                    if width.is_none_or(|w| end - start == w) {
                        ways[i + 1][end] = (ways[i + 1][end] + reached).min(2);
                        starts[i + 1][end] = start;
                    }
                }
            }
        }
        if ways[m][n] != 1 {
            return None;
        }
        let mut bounds = vec![n; m + 1];
        for i in (0..m).rev() {
            bounds[i] = starts[i + 1][bounds[i + 1]];
        }
        let mut tables: SmallVec<[(Option<SmartString>, usize); 2]> = SmallVec::new();
        let mut lower = Vec::with_capacity(n);
        for (i, leaf) in leaves.iter().enumerate() {
            tables.push((leaf.name.as_deref().map(SmartString::from), bounds[i]));
            for at in bounds[i]..bounds[i + 1] {
                lower.push(own(leaf, at - bounds[i], at)?.to_string());
            }
        }
        Some(Self {
            tables,
            columns: CompactArc::new(
                (0..columns.len())
                    .map(|i| format!("{RESOLVED}#{i}"))
                    .collect(),
            ),
            lower: CompactArc::new(lower),
            types: vec![DataType::Null; columns.len()],
            bare: columns.len(),
            merged: SmallVec::new(),
            rowids: SmallVec::new(),
            hidden: SmallVec::new(),
            returning_hidden: None,
            row_aliases: RowAliases::default(),
        })
    }

    /// The name qualifying the table whose columns include `index`, and the
    /// columns of that table
    pub(super) fn table(&self, index: usize) -> (Option<&SmartString>, std::ops::Range<usize>) {
        let at = self
            .tables
            .iter()
            .rposition(|(_, start)| *start <= index)
            .unwrap_or(0);
        let end = self
            .tables
            .get(at + 1)
            .map_or(self.lower.len(), |(_, start)| *start);
        (self.tables[at].0.as_ref(), self.tables[at].1..end)
    }

    /// The column the merged column read through column `at` is: `at`'s
    /// pair's, then each pair over it in turn, a join's pairs following its
    /// sides'; `at` itself outside every pair
    fn merged_at(&self, mut at: usize) -> usize {
        for &(left, right, slot) in &self.merged {
            if at == left || at == right {
                at = slot;
            }
        }
        at
    }

    /// An error when a column in `rest` is also named `name`: a reference to
    /// a name two columns have is ambiguous, in one table or in two
    fn unique(
        &self,
        rest: impl IntoIterator<Item = usize>,
        name: &str,
        spelled: &dyn std::fmt::Display,
    ) -> Result<()> {
        match rest.into_iter().any(|i| self.lower[i] == name) {
            true => Err(ambiguous_column(spelled)),
            false => Ok(()),
        }
    }
}

/// The scope of a join side's table: a stored table's with its rowid, any
/// other source's with its columns
pub(super) fn leaf_scope((name, schema, stored): &SideLeaf) -> Result<ScopeTable> {
    let name = name.as_deref().map(|n| SmartString::from(n.to_lowercase()));
    match stored {
        true => ScopeTable::of_table(name, schema, false),
        false => Ok(ScopeTable::of(name, schema)),
    }
}

/// The scope of each side of `join` over `sides`, its tables side by side,
/// read by position in the joined row
pub(super) fn side_scopes(
    join: &JoinTableSource,
    sides: &JoinSides,
) -> Result<Option<[ScopeTable; 2]>> {
    let side_scope = |expr: &Expression, side: &JoinSide| {
        ScopeTable::of_side(expr, &mut side.leaves.iter().map(leaf_scope))
    };
    let Some(left) = side_scope(&join.left, &sides[0])? else {
        return Ok(None);
    };
    let Some(right) = side_scope(&join.right, &sides[1])? else {
        return Ok(None);
    };
    Ok(Some([left, right]))
}

/// The equalities of the columns `join` merges by a NATURAL join or a USING
/// list over `sides`, each read by its place in the joined row, a side that
/// is a join read by its merged column; None when it merges none
pub(crate) fn merged_condition(
    join: &JoinTableSource,
    sides: &JoinSides,
) -> Result<Option<Expression>> {
    if join.using_columns.is_empty() && !join.join_type.to_uppercase().contains("NATURAL") {
        return Ok(None);
    }
    let Some([left, right]) = side_scopes(join, sides)? else {
        return Ok(None);
    };
    let inner = left.merged.len() + right.merged.len();
    let scope = ScopeTable::joined(join, left, right);
    let column = |at: usize| {
        let name = &scope.lower[at];
        Box::new(Expression::Column(ColumnRef {
            index: at as u32,
            name: ident(name, name),
        }))
    };
    let equalities = scope.merged[inner..].iter().map(|&(l, r, _)| {
        Expression::Infix(InfixExpression::new(
            Token::new(TokenType::Operator, "=", Position::default()),
            column(l),
            "=".to_string(),
            column(r),
        ))
    });
    Ok(crate::executor::utils::combine_predicates_with_and(
        equalities.collect(),
    ))
}

/// The leaf, after its tables', holding the merged columns of `join` over
/// `sides` when it is a side of another join: a full join's, under no name;
/// None for another join
pub(crate) fn merged_leaf(join: &JoinTableSource, sides: &JoinSides) -> Result<Option<SideLeaf>> {
    if !join.join_type.to_uppercase().contains("FULL") {
        return Ok(None);
    }
    let Some([left, right]) = side_scopes(join, sides)? else {
        return Ok(None);
    };
    let width = left.lower.len() + right.lower.len();
    let scope = ScopeTable::joined(join, left, right);
    let columns: Vec<SchemaColumn> = (width..scope.lower.len())
        .enumerate()
        .map(|(i, at)| SchemaColumn::new(i, &scope.columns[at], scope.types[at], true, false))
        .collect();
    Ok((!columns.is_empty()).then(|| (None, CompactArc::new(Schema::new("", columns)), false)))
}

/// The column of a `join_type` join's pair `left`, `right` its merged
/// column reads: a full join's `past`, a column after the joined row's
/// holding the pair's first value not NULL, a right join's right side's,
/// else the left side's
pub(crate) fn merged_slot(join_type: &str, left: usize, right: usize, past: usize) -> usize {
    let join_type = join_type.to_uppercase();
    match (join_type.contains("FULL"), join_type.contains("RIGHT")) {
        (true, _) => past,
        (false, true) => right,
        (false, false) => left,
    }
}

/// An error when a column of `merges`, the pairs a NATURAL join or a USING
/// list merges in `scope`, shares its name with another of its table
pub(super) fn merged_once(scope: &ScopeTable, merges: &[(usize, usize, usize)]) -> Result<()> {
    for &(left, right, _) in merges {
        for at in [left, right] {
            let (table, range) = scope.table(at);
            let name = scope.lower[at].as_str();
            let spelled = match table {
                None => name.to_string(),
                Some(table) => format!("{table}.{name}"),
            };
            scope.unique(range.filter(|&i| i != at), name, &spelled)?;
        }
    }
    Ok(())
}

/// The refusal of a name two columns carry
pub(crate) fn ambiguous_column(spelled: &dyn std::fmt::Display) -> Error {
    Error::invalid_argument(format!("column reference '{}' is ambiguous", spelled))
}

/// What an expression reads, one bit per scope of the chain: bit 0 the
/// block's own table, bit 1 the enclosing scope, and so on
pub(super) type Reads = u32;

/// What the walk over a statement a block runs whole meets: a name bound
/// beyond the block, with the depth of its scope in the block's chain and
/// its column there, a parameter, or a SELECT alias a key's subquery reads,
/// with whether it computes it or binds its name only
pub(super) enum Reach<'x> {
    Outer(&'x Expression, usize, usize),
    Param(&'x Expression),
    DistinctAlias(&'x SmartString, bool),
    /// An EXISTS's star of a table beyond its statement, which stands as
    /// NULLs: the depth of the star's scope in the block's chain, 0 for one
    /// inside the block, and its columns there
    OuterStar(usize, Shown),
}

/// One statement level of a [`StatementWalk`]: its scope, then those it
/// sees, the first `inside` of them inside the block, and its SELECT
/// aliases; `check` raises a name no scope has, for a clause nothing runs
#[derive(Clone)]
pub(super) struct Level<'s> {
    pub(super) scopes: Vec<&'s ScopeTable>,
    pub(super) inside: usize,
    pub(super) aliases: Vec<SmartString>,
    pub(super) check: Check,
    pub(super) distinct_key: bool,
}

/// Which clauses of a walked statement raise a name no scope has, since
/// the statement runs without them
#[derive(Clone, Copy, PartialEq)]
pub(super) enum Check {
    Off,
    Order,
    All,
    /// The whole expression is unused, so nested EXISTS filters bind too
    Names,
}

impl Check {
    fn rows(self) -> Self {
        match self {
            Self::Order => Self::Off,
            other => other,
        }
    }
}

/// A statement a block runs whole, its names bound as a block's are: the
/// nearest scope with that column, the statement's own SELECT aliases
/// among its own. A name bound beyond the block goes to `on`, which gives
/// what stands in its place
pub(super) struct StatementWalk<'w> {
    pub(super) executor: &'w Executor,
    pub(super) ctx: &'w ExecutionContext,
    pub(super) on: &'w mut dyn FnMut(Reach<'_>) -> Result<Option<Expression>>,
    /// Whether a view whose query only its run can name may run here; an
    /// EXPLAIN runs nothing
    pub(super) runs: bool,
    /// The SELECT aliases of the statements around the one walked, each with
    /// the scope count of its statement and whether its DISTINCT ON key is
    /// being bound. A bare name reads it ahead of columns farther out
    pub(super) visible: Vec<(SmartString, usize, bool)>,
    /// The CTEs of the WITH clauses around the statement walked, innermost
    /// last, with their columns: a FROM reads them ahead of any other name
    pub(super) ctes: Vec<(SmartString, Vec<String>)>,
}

impl StatementWalk<'_> {
    /// The subquery `sq` of a clause walked at `level`, which sees that
    /// level's SELECT aliases besides its scopes
    fn nested(
        &mut self,
        sq: &SelectStatement,
        level: &Level<'_>,
        (check, exists): (Check, bool),
    ) -> Result<SelectStatement> {
        let mark = self.visible.len();
        let owner = level.scopes.len();
        self.visible.extend(
            level
                .aliases
                .iter()
                .map(|alias| (alias.clone(), owner, level.distinct_key)),
        );
        let walked = self.statement_of(sq, &level.scopes, level.inside, check, exists);
        self.visible.truncate(mark);
        Ok(walked?.0)
    }

    /// Each subquery of `expr`, walked over the scopes `enclosing`
    pub(super) fn subqueries_of(
        &mut self,
        expr: &Expression,
        enclosing: &[&ScopeTable],
    ) -> Result<()> {
        let block = |walk: &mut Self, sq: &SelectStatement, exists: bool| {
            walk.statement_of(sq, enclosing, 0, Check::All, exists)
                .map(drop)
        };
        match expr {
            Expression::ScalarSubquery(sq) => block(self, &sq.subquery, false),
            Expression::Exists(exists) => block(self, &exists.subquery, true),
            Expression::AllAny(all_any) => {
                self.subqueries_of(&all_any.left, enclosing)?;
                block(self, &all_any.subquery, false)
            }
            other => for_each_child(other, &mut |child| self.subqueries_of(child, enclosing)),
        }
    }

    /// `stmt` over the scopes `enclosing`, nearest first, the first `inside`
    /// of them inside the block, with the names its rows have, as
    /// `output_names` gives them, and the scope its FROM gives it
    #[allow(clippy::type_complexity)]
    pub(super) fn statement(
        &mut self,
        stmt: &SelectStatement,
        enclosing: &[&ScopeTable],
        inside: usize,
        check: Check,
    ) -> Result<(SelectStatement, Vec<String>, ScopeTable)> {
        self.statement_of(stmt, enclosing, inside, check, false)
    }

    /// [`Self::statement`], of an EXISTS when `exists`
    #[allow(clippy::type_complexity)]
    pub(super) fn statement_of(
        &mut self,
        stmt: &SelectStatement,
        enclosing: &[&ScopeTable],
        inside: usize,
        check: Check,
        exists: bool,
    ) -> Result<(SelectStatement, Vec<String>, ScopeTable)> {
        // Its own CTEs are read by it and the statements inside it alone
        let mark = self.ctes.len();
        // A nested DISTINCT ON can also compute items its keys read
        let unused = exists
            && stmt.distinct_on.is_empty()
            && !grouped_block(stmt)
            && exists_rewrites_items(stmt, exists_drops_order(stmt));
        let read = (check, unused, exists, false);
        let walked = self.statement_in_scope(stmt, enclosing, inside, read);
        self.ctes.truncate(mark);
        walked
    }

    /// `with`'s CTEs, each walked over the scopes `enclosing` and then read
    /// by its name; a recursive one's members read it as its first does
    fn with_clause(
        &mut self,
        with: &WithClause,
        enclosing: &[&ScopeTable],
        inside: usize,
        check: Check,
    ) -> Result<WithClause> {
        let mut ctes = Vec::with_capacity(with.ctes.len());
        for cte in &with.ctes {
            let columns = |names: Vec<String>| -> Result<Vec<String>> {
                match cte.column_names.is_empty() {
                    true => Ok(names),
                    false => Ok(cte
                        .column_names
                        .iter()
                        .map(|c| c.value.to_string())
                        .collect()),
                }
            };
            let name = cte.name.value_lower.clone();
            if cte.is_recursive {
                let (_, names, _) =
                    self.statement(&first_branch_of(&cte.query), enclosing, inside, check)?;
                self.ctes.push((name.clone(), columns(names)?));
            }
            let (query, names, _) = self.statement(&cte.query, enclosing, inside, check)?;
            if !cte.is_recursive {
                self.ctes.push((name, columns(names)?));
            }
            ctes.push(CommonTableExpression {
                query: Box::new(query),
                ..cte.clone()
            });
        }
        Ok(WithClause {
            ctes,
            ..with.clone()
        })
    }

    /// [`Self::statement`] with the CTEs it reads in scope, of an EXISTS
    /// when `exists`; with `reports`, each of its aliases a subquery of its
    /// DISTINCT ON keys reads goes to `on`
    #[allow(clippy::type_complexity)]
    pub(super) fn statement_in_scope(
        &mut self,
        stmt: &SelectStatement,
        enclosing: &[&ScopeTable],
        inside: usize,
        (check, unused_items, exists, reports): (Check, bool, bool, bool),
    ) -> Result<(SelectStatement, Vec<String>, ScopeTable)> {
        let with = match &stmt.with {
            Some(with) => Some(self.with_clause(with, enclosing, inside, check)?),
            None => None,
        };
        let (table_expr, own) = self.from(
            stmt.table_expr.as_deref(),
            enclosing,
            inside,
            (check, false),
        )?;
        let outer_stars = match exists {
            true => outer_stars_as_nulls(stmt, &own, enclosing)?,
            false => None,
        };
        if outer_stars.is_some() {
            for item in &stmt.columns {
                let Expression::QualifiedStar(star) = item else {
                    continue;
                };
                if qualified_star_columns(star, &own).is_ok() {
                    continue;
                }
                let (at, columns) = qualified_star_at(star, enclosing)?;
                (self.on)(Reach::OuterStar((at + 1).saturating_sub(inside), columns))?;
            }
        }
        let stmt = outer_stars.as_ref().unwrap_or(stmt);
        let mut scopes = Vec::with_capacity(enclosing.len() + 1);
        scopes.push(&own);
        scopes.extend_from_slice(enclosing);
        let aliases = stmt
            .columns
            .iter()
            .filter_map(|item| match item {
                Expression::Aliased(aliased) => Some(aliased.alias.value_lower.clone()),
                _ => None,
            })
            .collect();
        // A SELECT item reads no alias of its own list; the clauses after it
        // do. Its names are bound even where the statement runs without it
        let items = Level {
            scopes: scopes.clone(),
            inside: inside + 1,
            aliases: Vec::new(),
            distinct_key: false,
            check: match (unused_items, check) {
                (true, _) => Check::Names,
                (false, Check::Order) => Check::All,
                (false, check) => check,
            },
        };
        // An item its WHERE or ORDER BY reads by its alias is computed
        let computed = Level {
            check: match check {
                Check::Order => Check::All,
                check => check,
            },
            ..items.clone()
        };
        let read_by_clause = match unused_items {
            true => clause_read_items(stmt, &own.columns),
            false => Vec::new(),
        };
        let level = Level {
            scopes,
            inside: inside + 1,
            aliases,
            check: check.rows(),
            distinct_key: false,
        };
        let sorted = Level {
            check: if check == Check::Order {
                Check::All
            } else {
                check
            },
            ..level.clone()
        };
        // A count is read before any row: no row is in its scope, an
        // enclosing one included
        let counted = Level {
            scopes: Vec::new(),
            aliases: Vec::new(),
            ..level.clone()
        };
        let names = output_names(stmt, &own, false)?;
        // Its ORDER BY positions count the columns it shows, whether or not
        // it ever runs
        if let Some(position) =
            crate::parser::scope::order_position_outside(stmt, Some(names.len()))
        {
            return Err(Error::invalid_argument(
                crate::parser::scope::order_position_message(position.value),
            ));
        }
        let all = |walk: &mut Self, exprs: &[Expression]| {
            exprs
                .iter()
                .map(|e| walk.expr(e, &level))
                .collect::<Result<Vec<_>>>()
        };
        let one = |walk: &mut Self, expr: &Option<Box<Expression>>| {
            expr.as_deref()
                .map(|e| walk.expr(e, &level).map(Box::new))
                .transpose()
        };
        let count = |walk: &mut Self, expr: &Option<Box<Expression>>| {
            expr.as_deref()
                .map(|e| walk.expr(e, &counted).map(Box::new))
                .transpose()
        };
        let order = |walk: &mut Self, order: &[OrderByExpression], at: &Level<'_>| {
            order
                .iter()
                .map(|o| {
                    Ok(OrderByExpression {
                        expression: walk.expr(&o.expression, at)?,
                        ..o.clone()
                    })
                })
                .collect::<Result<Vec<_>>>()
        };
        let group_by = match &stmt.group_by.modifier {
            GroupByModifier::GroupingSets(sets) => GroupByClause::grouping_sets(
                sets.iter()
                    .map(|set| all(self, set))
                    .collect::<Result<_>>()?,
            ),
            modifier => GroupByClause {
                columns: all(self, &stmt.group_by.columns)?,
                modifier: modifier.clone(),
            },
        };
        let walked = SelectStatement {
            distinct_on: if reports && !stmt.distinct_on.is_empty() {
                let key_level = Level {
                    distinct_key: true,
                    ..level.clone()
                };
                stmt.distinct_on
                    .iter()
                    .map(|key| self.expr(key, &key_level))
                    .collect::<Result<_>>()?
            } else {
                all(self, &stmt.distinct_on)?
            },
            columns: stmt
                .columns
                .iter()
                .enumerate()
                .map(
                    |(at, e)| match read_by_clause.get(at).copied().unwrap_or(false) {
                        true => self.item(e, &computed),
                        false => self.item(e, &items),
                    },
                )
                .collect::<Result<_>>()?,
            table_expr: table_expr.map(Box::new),
            where_clause: one(self, &stmt.where_clause)?,
            group_by,
            having: one(self, &stmt.having)?,
            window_defs: stmt
                .window_defs
                .iter()
                .map(|def| {
                    Ok(WindowDefinition {
                        partition_by: all(self, &def.partition_by)?,
                        order_by: order(self, &def.order_by, &level)?,
                        frame: def
                            .frame
                            .as_ref()
                            .map(|frame| self.frame(frame, &level))
                            .transpose()?,
                        name: def.name.clone(),
                    })
                })
                .collect::<Result<_>>()?,
            order_by: order(self, &stmt.order_by, &sorted)?,
            limit: count_reads_column(stmt).and_then(|()| count(self, &stmt.limit))?,
            offset: count(self, &stmt.offset)?,
            set_operations: stmt
                .set_operations
                .iter()
                .map(|op| {
                    let (right, ..) = self.statement(&op.right, enclosing, inside, check)?;
                    Ok(SetOperation {
                        operation: op.operation.clone(),
                        right: Box::new(right),
                    })
                })
                .collect::<Result<_>>()?,
            with,
            ..stmt.clone()
        };
        Ok((walked, names, own))
    }

    /// A FROM walked over the scopes it sees, `enclosing` and not its
    /// siblings, and the scope it gives its statement; a table `joined`
    /// carries no row id slot, as a join reads none
    pub(super) fn from(
        &mut self,
        table_expr: Option<&Expression>,
        enclosing: &[&ScopeTable],
        inside: usize,
        (check, joined): (Check, bool),
    ) -> Result<(Option<Expression>, ScopeTable)> {
        // A FROM runs with its statement unless no clause of it does
        let check = check.rows();
        let beside = Level {
            scopes: enclosing.to_vec(),
            inside,
            aliases: Vec::new(),
            check,
            distinct_key: false,
        };
        let untyped = |name: Option<&SmartString>, columns: &[String]| {
            let schema = untyped_schema(name.map_or("", |n| n.as_str()), columns);
            ScopeTable::of(name.cloned(), &schema)
        };
        let Some(table_expr) = table_expr else {
            return Ok((None, ScopeTable::unnamed()));
        };
        let scope = match table_expr {
            Expression::TableSource(ts) => {
                let name = ts.alias.as_ref().unwrap_or(&ts.name).value_lower.clone();
                let lower = &ts.name.value_lower;
                let walked_cte = self.ctes.iter().rev().find(|(cte, _)| cte == lower);
                if let Some((_, columns)) = walked_cte {
                    let scope = untyped(Some(&name), columns);
                    return Ok((Some(table_expr.clone()), scope));
                }
                match self.executor.named(self.ctx, lower)? {
                    Named::Cte((columns, _)) => untyped(Some(&name), columns),
                    Named::View(view) => untyped(
                        Some(&name),
                        &view_names(
                            self.executor,
                            &view,
                            self.ctx,
                            self.runs && check != Check::Names,
                        )?,
                    ),
                    Named::Table => {
                        let schema =
                            self.executor
                                .engine
                                .get_table_schema(lower)
                                .map_err(|e| match e {
                                    Error::TableNotFound(_) => {
                                        Error::TableOrViewNotFound(ts.name.value.to_string())
                                    }
                                    other => other,
                                })?;
                        // A table read AS OF has no rowid
                        match ts.as_of {
                            Some(_) => ScopeTable::of(name, &schema),
                            None => ScopeTable::of_table(name, &schema, !joined)?,
                        }
                    }
                }
            }
            Expression::ValuesSource(values) => {
                let rows = values
                    .rows
                    .iter()
                    .map(|row| row.iter().map(|e| self.expr(e, &beside)).collect())
                    .collect::<Result<_>>()?;
                let name = values.alias.as_ref().map(|a| a.value_lower.clone());
                let scope = untyped(name.as_ref(), &Executor::values_columns(values));
                let walked = ValuesTableSource {
                    rows,
                    ..(**values).clone()
                };
                return Ok((Some(Expression::ValuesSource(Box::new(walked))), scope));
            }
            Expression::FunctionTableSource(function) => {
                let arguments = function
                    .arguments
                    .iter()
                    .map(|e| self.expr(e, &beside))
                    .collect::<Result<_>>()?;
                let name = &function
                    .alias
                    .as_ref()
                    .unwrap_or(&function.function)
                    .value_lower;
                let scope = untyped(Some(name), &Executor::tvf_columns(function)?);
                let walked = FunctionTableSource {
                    arguments,
                    ..(**function).clone()
                };
                return Ok((
                    Some(Expression::FunctionTableSource(Box::new(walked))),
                    scope,
                ));
            }
            Expression::SubquerySource(derived) => {
                let (subquery, names, own) =
                    self.statement(&derived.subquery, enclosing, inside, check)?;
                let name = derived.alias.as_ref().map(|a| a.value_lower.clone());
                let scope = match derived.keeps_names {
                    true => untyped(name.as_ref(), &output_names(&derived.subquery, &own, true)?),
                    false => untyped(name.as_ref(), &names),
                };
                let walked = SubqueryTableSource {
                    subquery: Box::new(subquery),
                    ..(**derived).clone()
                };
                return Ok((Some(Expression::SubquerySource(Box::new(walked))), scope));
            }
            // Each side sees what the join does, not its sibling; the ON
            // sees both, as the statement's other clauses do
            Expression::JoinSource(join) => {
                let (left, left_scope) =
                    self.from(Some(&join.left), enclosing, inside, (check, true))?;
                let (right, right_scope) =
                    self.from(Some(&join.right), enclosing, inside, (check, true))?;
                let (Some(left), Some(right)) = (left, right) else {
                    return Err(Error::internal("a join side without a source"));
                };
                let scope = ScopeTable::joined(join, left_scope, right_scope);
                let condition = match join.condition.as_deref() {
                    Some(on) => {
                        let mut scopes = Vec::with_capacity(enclosing.len() + 1);
                        scopes.push(&scope);
                        scopes.extend_from_slice(enclosing);
                        let level = Level {
                            scopes,
                            inside: inside + 1,
                            aliases: Vec::new(),
                            check,
                            distinct_key: false,
                        };
                        Some(Box::new(self.expr(on, &level)?))
                    }
                    None => None,
                };
                let walked = JoinTableSource {
                    left: Box::new(left),
                    right: Box::new(right),
                    condition,
                    ..(**join).clone()
                };
                return Ok((Some(Expression::JoinSource(Box::new(walked))), scope));
            }
            _ => {
                return Err(Error::internal(
                    "a derived table's FROM the family does not read",
                ))
            }
        };
        Ok((Some(table_expr.clone()), scope))
    }

    /// `expr` at `level`, each name bound beyond the block replaced
    pub(super) fn expr(&mut self, expr: &Expression, level: &Level<'_>) -> Result<Expression> {
        let chain = Chain {
            scopes: &level.scopes,
        };
        let beyond = |depth: usize| depth.checked_sub(level.inside).map(|d| d + 1);
        let nested = |exists: bool| match (level.check, exists) {
            (Check::All, true) => Check::Order,
            (check, _) => check,
        };
        match expr {
            Expression::Identifier(id) => {
                if level.aliases.contains(&id.value_lower) {
                    return Ok(expr.clone());
                }
                // The scope of the nearest statement around it with that alias;
                // only a column of a scope up to it comes before the alias
                let alias = self
                    .visible
                    .iter()
                    .rev()
                    .find(|(name, ..)| *name == id.value_lower)
                    .and_then(|(_, owner, key)| {
                        level.scopes.len().checked_sub(*owner).map(|at| (at, *key))
                    });
                let near = Chain {
                    scopes: alias.map_or(&level.scopes[..], |(at, _)| &level.scopes[..=at]),
                };
                match near.bare(id) {
                    Ok(Some((depth, index))) => {
                        near.check_read(depth, index)?;
                        match beyond(depth) {
                            Some(depth) => self.outer(expr, depth, index),
                            None => Ok(expr.clone()),
                        }
                    }
                    // An alias of a statement around it is read at its run
                    Err(Error::ColumnNotFound(_)) if alias.is_some() => {
                        if matches!(alias, Some((_, true))) {
                            let computed = level.check != Check::Names;
                            (self.on)(Reach::DistinctAlias(&id.value_lower, computed))?;
                        }
                        Ok(expr.clone())
                    }
                    Err(e) if level.check != Check::Off => Err(e),
                    _ => Ok(expr.clone()),
                }
            }
            Expression::QualifiedIdentifier(q) => {
                let qualifier = &q.qualifier.value_lower;
                let named = level.scopes.iter().position(|scope| {
                    (scope.tables.iter()).any(|(name, _)| name.as_ref() == Some(qualifier))
                });
                if named.and_then(beyond).is_some() || level.check != Check::Off {
                    let (depth, index) =
                        chain.qualified(qualifier, &q.name.value_lower, q.name.quoted, q)?;
                    chain.check_read(depth, index)?;
                    if let Some(depth) = beyond(depth) {
                        return self.outer(expr, depth, index);
                    }
                }
                Ok(expr.clone())
            }
            Expression::Parameter(_) => {
                (self.on)(Reach::Param(expr))?;
                Ok(expr.clone())
            }
            Expression::ScalarSubquery(sq) => Ok(Expression::ScalarSubquery(ScalarSubquery {
                token: sq.token.clone(),
                subquery: Box::new(self.nested(&sq.subquery, level, (nested(false), false))?),
            })),
            Expression::Exists(exists) => Ok(Expression::Exists(ExistsExpression {
                token: exists.token.clone(),
                subquery: Box::new(self.nested(&exists.subquery, level, (nested(true), true))?),
            })),
            Expression::AllAny(all_any) => Ok(Expression::AllAny(AllAnyExpression {
                left: Box::new(self.expr(&all_any.left, level)?),
                subquery: Box::new(self.nested(
                    &all_any.subquery,
                    level,
                    (nested(false), false),
                )?),
                ..all_any.clone()
            })),
            Expression::Aliased(aliased) => Ok(Expression::Aliased(AliasedExpression {
                expression: Box::new(self.expr(&aliased.expression, level)?),
                ..aliased.clone()
            })),
            other => rebuild(other, &mut |child| self.expr(child, level)),
        }
    }

    /// What stands for the enclosing name `expr`: a slot spelled as `expr` is,
    /// so every name the statement derives from it is the one written
    fn outer(&mut self, expr: &Expression, depth: usize, index: usize) -> Result<Expression> {
        let stands = (self.on)(Reach::Outer(expr, depth, index))?
            .ok_or_else(|| Error::internal("an enclosing name without its slot"))?;
        Ok(spelled_as(stands, expr.to_string()))
    }

    /// The SELECT item `item`, walked; an enclosing column that is the whole
    /// item stands as a slot under the column's own name, as the item's name
    fn item(&mut self, item: &Expression, level: &Level<'_>) -> Result<Expression> {
        let walked = self.expr(item, level)?;
        Ok(match item {
            Expression::Identifier(_) | Expression::QualifiedIdentifier(_) => {
                spelled_as(walked, item_name(item))
            }
            _ => walked,
        })
    }

    /// The frame of a named window, its offsets walked
    fn frame(&mut self, frame: &WindowFrame, level: &Level<'_>) -> Result<WindowFrame> {
        let mut bound = |bound: &WindowFrameBound| -> Result<WindowFrameBound> {
            Ok(match bound {
                WindowFrameBound::Preceding(offset) => {
                    WindowFrameBound::Preceding(Box::new(self.expr(offset, level)?))
                }
                WindowFrameBound::Following(offset) => {
                    WindowFrameBound::Following(Box::new(self.expr(offset, level)?))
                }
                other => other.clone(),
            })
        };
        Ok(WindowFrame {
            unit: frame.unit,
            start: bound(&frame.start)?,
            end: frame.end.as_ref().map(&mut bound).transpose()?,
        })
    }
}

/// Writes each NATURAL join of `from`, whose tables `own` holds from its
/// table `next` on, as a USING list of the columns it merges, or as ON TRUE
/// when it merges none, and each source of a column in `keyed` as
/// [`keyed_source`]; the lower-case names of the columns `from` shows
fn sources_spelled(
    from: &mut Expression,
    own: &ScopeTable,
    keyed: &[usize],
    next: &mut usize,
) -> Vec<String> {
    let Expression::JoinSource(join) = from else {
        let at = *next;
        *next += 1;
        let end = own.tables.get(at + 1).map_or(own.lower.len(), |t| t.1);
        let columns = own.tables.get(at).map_or(end..end, |t| t.1..end);
        if keyed.iter().any(|at| columns.contains(at)) {
            *from = keyed_source(from.clone(), own, columns.clone(), keyed);
        }
        return (own.shown(columns))
            .map(|at| own.lower[at].clone())
            .collect();
    };
    let mut names = sources_spelled(&mut join.left, own, keyed, next);
    let right = sources_spelled(&mut join.right, own, keyed, next);
    let join_type = join.join_type.to_uppercase();
    if join_type.contains("NATURAL") {
        let mut merged: Vec<&String> = Vec::new();
        for name in names.iter().filter(|name| right.contains(name)) {
            if !merged.contains(&name) {
                merged.push(name);
            }
        }
        join.using_columns = merged.into_iter().map(|name| ident(name, name)).collect();
        if join.using_columns.is_empty() {
            join.condition = Some(Box::new(value_to_expression(&Value::Boolean(true))));
        }
        join.join_type = match join_type.replace("NATURAL", "").trim() {
            "" => "INNER".into(),
            kind => kind.into(),
        };
    }
    // The merged columns of a full join are a table of the scope of their own
    let merges = |name: &Identifier| {
        let name = name.value_lower.as_str();
        names.iter().any(|c| c == name) && right.iter().any(|c| c == name)
    };
    if join_type.contains("FULL") && join.using_columns.iter().any(merges) {
        *next += 1;
    }
    names.extend(right);
    names
}

impl Executor {
    /// `stmt` as every path runs it: without the stars and NATURAL joins a
    /// hidden column would show in, and without rowids. None when it is that
    #[inline(never)]
    pub(crate) fn columns_spelled(
        &self,
        stmt: &SelectStatement,
        classification: &QueryClassification,
        ctx: &ExecutionContext,
    ) -> Result<Option<SelectStatement>> {
        let grouped = classification.has_aggregation || classification.has_group_by;
        let shown = self.hidden_columns_spelled(stmt, grouped, ctx)?;
        let rowids = match classification.names_rowid {
            true => self.rowids_spelled(shown.as_ref().unwrap_or(stmt), ctx)?,
            false => None,
        };
        Ok(rowids.or(shown))
    }

    /// `stmt` when its FROM reads a system-versioned table: each star written
    /// as the columns it shows, under the names its run gives them, and each
    /// NATURAL join as the columns it merges. A star of a `grouped` one
    /// stays: that is refused there. None when it reads none, or has neither
    fn hidden_columns_spelled(
        &self,
        stmt: &SelectStatement,
        grouped: bool,
        ctx: &ExecutionContext,
    ) -> Result<Option<SelectStatement>> {
        fn natural(from: &Expression) -> bool {
            matches!(from, Expression::JoinSource(join)
                if join.join_type.to_uppercase().contains("NATURAL")
                    || natural(&join.left)
                    || natural(&join.right))
        }
        let star =
            |item: &Expression| matches!(item, Expression::Star(_) | Expression::QualifiedStar(_));
        if !self.engine.has_versioned_tables()
            || !stmt.columns.iter().any(star) && !stmt.table_expr.as_deref().is_some_and(natural)
        {
            return Ok(None);
        }
        let (_, own) = self.statement_walked(stmt, ctx, Vec::new())?;
        if own.hidden.is_empty() {
            return Ok(None);
        }
        let mut spelled = stmt.clone();
        let mut keyed = Vec::new();
        if !grouped {
            spelled.columns.clear();
        }
        for item in stmt.columns.iter().filter(|_| !grouped) {
            let shown = match item {
                Expression::Star(_) => star_columns(&own, own.columns.len()),
                Expression::QualifiedStar(star) => qualified_star_columns(star, &own)?.collect(),
                item => {
                    spelled.columns.push(item.clone());
                    continue;
                }
            };
            let bare = matches!(item, Expression::QualifiedStar(_));
            for at in shown {
                (spelled.columns).push(star_column(&own, at, bare, &mut keyed));
            }
        }
        if let Some(from) = spelled.table_expr.as_deref_mut() {
            sources_spelled(from, &own, &keyed, &mut 0);
        }
        Ok(Some(spelled))
    }

    /// `stmt` with each rowid its own FROM's stored tables read, outside its
    /// subqueries, spelled as the column it reads under its entry's name: the
    /// primary key, or the row id slot of a lone table without one; each
    /// SELECT item so changed named as written. None when it spells none
    pub(crate) fn rowids_spelled(
        &self,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
    ) -> Result<Option<SelectStatement>> {
        let rowids = self.rowid_entries(stmt, stmt.table_expr.as_deref().as_slice(), ctx, &[])?;
        distinct_rowid_order(stmt, &rowids)?;
        let spell = |rowids: &RowidEntries, expr: &Expression| -> Result<Option<Expression>> {
            rowids.unique(expr)?;
            let Some((name, schema)) = rowids.stored(expr) else {
                return Ok(None);
            };
            let column = match schema.rowid_column() {
                Some(key) => schema.columns[key].name.as_str(),
                None if rowids.entries.len() == 1 => ROWID_SLOT,
                None => return Ok(None),
            };
            let mut spelled = qualified_reference(name, column);
            // A key named as a literal is spelled quoted, read as the column
            if let Expression::QualifiedIdentifier(q) = &mut spelled {
                q.name.quoted = matches!(q.name.value_lower.as_str(), "true" | "false");
            }
            Ok(Some(spelled))
        };
        let mut spelled = |expr: &Expression| spell(&rowids, expr);
        // A join condition reads the entries of its own two sides
        let mut on = |sides: [&Expression; 2], condition: &Expression| -> Result<Expression> {
            if !expr_names_rowid(condition) {
                return Ok(condition.clone());
            }
            let rowids = self.rowid_entries(stmt, &sides, ctx, &[])?;
            rowids_respelled(condition, &mut |expr| spell(&rowids, expr))
        };
        // A set operation's ORDER BY key past a star counts the columns the
        // star shows over the statement's own scope, when that is known
        let star =
            |item: &Expression| matches!(item, Expression::Star(_) | Expression::QualifiedStar(_));
        let own = match !stmt.set_operations.is_empty() && stmt.columns.iter().any(star) {
            true => self.statement_walked(stmt, ctx, Vec::new()).ok(),
            false => None,
        };
        let shown = |item: &Expression| {
            let (_, own) = own.as_ref()?;
            match item {
                Expression::Star(_) => Some(star_width(own, own.columns.len())),
                Expression::QualifiedStar(star) => {
                    qualified_star_columns(star, own).ok().map(Iterator::count)
                }
                _ => None,
            }
        };
        let spelled = spelled_statement(stmt, &mut spelled, &mut on, &shown)?;
        Ok((spelled != *stmt).then_some(spelled))
    }

    /// An error when `stmt`, under the CTEs `around`, is a SELECT DISTINCT
    /// whose ORDER BY reads a stored table's rowid that only a star covers
    pub(super) fn check_distinct_rowid_order(
        &self,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
        around: &[(SmartString, Vec<String>)],
    ) -> Result<()> {
        if !stmt.distinct || stmt.order_by.is_empty() || !names_rowid(stmt) {
            return Ok(());
        }
        let from = stmt.table_expr.as_deref();
        distinct_rowid_order(
            stmt,
            &self.rowid_entries(stmt, from.as_slice(), ctx, around)?,
        )
    }

    /// The entries of `from`, part of `stmt`'s FROM, as a rowid reads them,
    /// a name read as its own CTE, then one of `around`, innermost last,
    /// then as `ctx` reads it
    fn rowid_entries(
        &self,
        stmt: &SelectStatement,
        from: &[&Expression],
        ctx: &ExecutionContext,
        around: &[(SmartString, Vec<String>)],
    ) -> Result<RowidEntries> {
        let names =
            |query: &SelectStatement| self.statement_names_under(query, ctx, around.to_vec());
        let mut leaves = Vec::new();
        for from in from {
            from_leaves(from, &mut leaves);
        }
        let cte = |name: &str| {
            let ctes = stmt.with.iter().flat_map(|with| &with.ctes);
            ctes.into_iter().find(|cte| cte.name.value_lower == name)
        };
        let outer = |name: &str| around.iter().rev().find(|(cte, _)| cte == name);
        // Whether output columns hold a `_rowid_`; None for unknown ones
        let column = |names: &[String]| names.iter().any(|c| c.eq_ignore_ascii_case(ROWID_NAME));
        let holds = |names: Result<Vec<String>>| names.ok().map(|names| column(&names));
        // Each entry's name and its table's schema; None for an entry that
        // reads no stored table's rows, which `others` says may still hold
        // a `_rowid_` a bare one would read, and `holders` counts when known
        let mut entries: SmallVec<[Option<NamedSchema>; 2]> = SmallVec::new();
        let (mut others, mut holders) = (false, 0);
        for leaf in leaves {
            let (entry, held) = match leaf {
                Expression::TableSource(ts) if ts.as_of.is_some() => (None, None),
                Expression::TableSource(ts) => {
                    match (cte(&ts.name.value_lower), outer(&ts.name.value_lower)) {
                        (Some(cte), _) if cte.column_names.is_empty() => {
                            (None, holds(names(&cte.query)))
                        }
                        (Some(_), _) => (None, Some(false)),
                        (None, Some((_, columns))) => (None, Some(column(columns))),
                        (None, None) => match self.named(ctx, &ts.name.value_lower)? {
                            Named::Table => {
                                let schema = self.engine.get_table_schema(&ts.name.value_lower);
                                let name = ts.alias.as_ref().unwrap_or(&ts.name);
                                let entry = schema.ok().map(|s| (name.value_lower.clone(), s));
                                (entry, Some(false))
                            }
                            Named::Cte((columns, _)) => (None, Some(column(columns))),
                            Named::View(view) => (None, holds(view_names(self, &view, ctx, false))),
                        },
                    }
                }
                Expression::SubquerySource(derived) => (None, holds(names(&derived.subquery))),
                Expression::ValuesSource(_) | Expression::FunctionTableSource(_) => {
                    (None, Some(false))
                }
                _ => (None, None),
            };
            others |= held != Some(false);
            holders += usize::from(held == Some(true));
            entries.push(entry);
        }
        Ok(RowidEntries {
            entries,
            others,
            holders,
        })
    }
}

/// A FROM entry's name and its stored table's schema
type NamedSchema = (SmartString, CompactArc<Schema>);

/// A statement's FROM entries, each with its stored table's schema or None
/// when it reads none, and whether such another may hold a `_rowid_`
struct RowidEntries {
    entries: SmallVec<[Option<NamedSchema>; 2]>,
    others: bool,
    /// The entries known to have a `_rowid_` output column
    holders: usize,
}

impl RowidEntries {
    /// An error for a bare rowid two entries may read: two stored tables,
    /// or one and a source with a `_rowid_` column
    fn unique(&self, rowid: &Expression) -> Result<()> {
        let tables = self.entries.iter().flatten().count();
        match rowid {
            Expression::Identifier(id) if tables > 0 && tables + self.holders > 1 => {
                Err(ambiguous_column(&id.value))
            }
            _ => Ok(()),
        }
    }

    /// The stored entry whose identity `rowid` reads: a bare one reads the
    /// one stored table's when no other entry can hold one
    fn stored(&self, rowid: &Expression) -> Option<&NamedSchema> {
        let mut stored = self.entries.iter().flatten();
        match rowid {
            Expression::QualifiedIdentifier(q) => {
                stored.find(|(name, _)| *name == q.qualifier.value_lower)
            }
            Expression::Identifier(_) => match (stored.next(), stored.next()) {
                (Some(entry), None) if !self.others => Some(entry),
                _ => None,
            },
            _ => None,
        }
    }
}

/// Under SELECT DISTINCT, an error for an ORDER BY key the list selects
/// only through a star covering a stored table's rowid, which no star shows
fn distinct_rowid_order(stmt: &SelectStatement, rowids: &RowidEntries) -> Result<()> {
    let shown = |rowid: &Expression| rowids.stored(rowid).is_none();
    match crate::parser::scope::distinct_key_unshown(stmt, &shown) {
        Some(key) => Err(Error::invalid_argument(
            crate::parser::scope::distinct_key_message(key),
        )),
        None => Ok(()),
    }
}

/// Each FROM entry of `from` past its joins
fn from_leaves<'e>(from: &'e Expression, out: &mut Vec<&'e Expression>) {
    match from {
        Expression::JoinSource(join) => {
            from_leaves(&join.left, out);
            from_leaves(&join.right, out);
        }
        other => out.push(other),
    }
}

/// `stmt` with each rowid outside its subqueries replaced as `spelled` says,
/// each join condition as `on` spells it over its two sides, each SELECT
/// item so changed named as written
fn spelled_statement(
    stmt: &SelectStatement,
    spelled: &mut dyn FnMut(&Expression) -> Result<Option<Expression>>,
    on: &mut dyn FnMut([&Expression; 2], &Expression) -> Result<Expression>,
    star_width: &dyn Fn(&Expression) -> Option<usize>,
) -> Result<SelectStatement> {
    let mut spell = |expr: &Expression| rowids_respelled(expr, spelled);
    let mut out = stmt.clone();
    if let Some(from) = out.table_expr.as_deref_mut() {
        spell_join_conditions(from, on)?;
    }
    for item in &mut out.columns {
        let written = item.clone();
        let walked = match &written {
            Expression::Aliased(a) => {
                let mut a = a.clone();
                *a.expression = spell(&a.expression)?;
                Expression::Aliased(a)
            }
            other => spell(other)?,
        };
        *item = named_as_written(walked, &written);
    }
    let sets = match &mut out.group_by.modifier {
        GroupByModifier::GroupingSets(sets) => sets.as_mut_slice(),
        _ => &mut [],
    };
    // A set operation's ORDER BY sorts its output: a key names an output
    // column, or is an item's expression, which reads that item's position
    // in the output, a star counting the columns it shows
    let position = |identity: &ExprKey| -> Option<usize> {
        let mut at = 0;
        for item in &stmt.columns {
            if ExprKey::of(unaliased(item)) == *identity {
                return Some(at + 1);
            }
            at += match item {
                Expression::Star(_) | Expression::QualifiedStar(_) => star_width(item)?,
                _ => 1,
            };
        }
        None
    };
    let order_by = match stmt.set_operations.is_empty() {
        true => out.order_by.as_mut_slice(),
        false => {
            for key in &mut out.order_by {
                // Only a key the spelling changes moves; a position stays one
                let moves = !matches!(
                    key.expression,
                    Expression::Identifier(_) | Expression::QualifiedIdentifier(_)
                ) && expr_names_rowid(&key.expression);
                if let Some(at) = position(&ExprKey::of(&key.expression)).filter(|_| moves) {
                    key.expression = value_to_expression(&Value::Integer(at as i64));
                }
            }
            &mut []
        }
    };
    for expr in out
        .distinct_on
        .iter_mut()
        .chain(out.group_by.columns.iter_mut())
        .chain(sets.iter_mut().flatten())
        .chain(out.where_clause.as_deref_mut())
        .chain(out.having.as_deref_mut())
        .chain(order_by.iter_mut().map(|o| &mut o.expression))
    {
        *expr = spell(expr)?;
    }
    for window in &mut out.window_defs {
        let keys = window.order_by.iter_mut().map(|o| &mut o.expression);
        for expr in window.partition_by.iter_mut().chain(keys) {
            *expr = spell(expr)?;
        }
    }
    Ok(out)
}

/// Each join condition of `from` replaced by `spell`'s answer for it over
/// the join's two sides
fn spell_join_conditions(
    from: &mut Expression,
    spell: &mut dyn FnMut([&Expression; 2], &Expression) -> Result<Expression>,
) -> Result<()> {
    if let Expression::JoinSource(join) = from {
        spell_join_conditions(&mut join.left, spell)?;
        spell_join_conditions(&mut join.right, spell)?;
        if let Some(condition) = join.condition.as_deref() {
            let spelled = spell([&join.left, &join.right], condition)?;
            join.condition = Some(Box::new(spelled));
        }
    }
    Ok(())
}

/// `stands`, when it is a parameter, spelled `name`; a parameter is read by
/// its index, so its spelling only names it
fn spelled_as(stands: Expression, name: String) -> Expression {
    match stands {
        Expression::Parameter(parameter) => Expression::Parameter(Parameter {
            name: SmartString::from_string(name),
            ..parameter
        }),
        other => other,
    }
}

/// The names `stmt`'s rows have over its FROM's scope `own` as a source
/// reads them: a star's columns by their own names, a merged pair once,
/// every other item by `item_name`; as its run names them when `shown`
fn output_names(stmt: &SelectStatement, own: &ScopeTable, shown: bool) -> Result<Vec<String>> {
    let column = |at: usize| match shown {
        true => run_name(own, at),
        false => bare_name(&own.columns[at]).to_string(),
    };
    let mut names = Vec::with_capacity(stmt.columns.len());
    for item in &stmt.columns {
        match item {
            Expression::Star(_) => {
                names.extend(star_columns(own, own.columns.len()).into_iter().map(column))
            }
            Expression::QualifiedStar(star) => {
                names.extend(qualified_star_columns(star, own)?.map(column))
            }
            _ => names.push(item_name(item)),
        }
    }
    Ok(names)
}

/// The name a statement's run gives column `at` of its FROM's scope `own`:
/// a join's column under its table's name, unless a merged pair's or of a
/// table without one
fn run_name(own: &ScopeTable, at: usize) -> String {
    let (table, _) = own.table(at);
    match table.filter(|_| own.tables.len() > 1 && !own.merged.iter().any(|m| m.2 == at)) {
        None => own.columns[at].clone(),
        Some(table) => qualified(table, &own.columns[at]),
    }
}

/// A name no statement can spell, for the column or the source that starts at
/// column `at` of a FROM's scope
fn star_key(at: usize) -> String {
    format!("star{RESOLVED}{at}")
}

/// Column `at` of a FROM's scope `own` as an expression only it answers to:
/// its quoted name where that is one column's, a full join's merged column
/// as the first value of its pair, else its [`star_key`], noted in `keyed`
/// for [`keyed_source`] to give
fn star_read(own: &ScopeTable, at: usize, keyed: &mut Vec<usize>) -> Expression {
    let quoted = |value: &str, lower: &str| Identifier {
        quoted: true,
        ..ident(value, lower)
    };
    let (table, _) = own.table(at);
    let name = quoted(&own.columns[at], &own.lower[at]);
    let qualified = table.map(|table| {
        Expression::QualifiedIdentifier(QualifiedIdentifier {
            qualifier: ident(table, table),
            name: name.clone(),
        })
    });
    let scopes = [own];
    let chain = Chain { scopes: &scopes };
    let read = (qualified.into_iter().chain([Expression::Identifier(name)]))
        .find(|read| matches!(chain.resolve(read), Ok(Some((_, found))) if found == at));
    if let Some(read) = read {
        return read;
    }
    let pair = own.merged.iter().find(|m| m.2 == at);
    if let Some(&(left, right, _)) = pair.filter(|m| m.0 != at && m.1 != at) {
        return Expression::FunctionCall(Box::new(FunctionCall {
            token: Token::new(TokenType::Identifier, "COALESCE", Position::default()),
            function: SmartString::from("COALESCE"),
            arguments: [left, right].map(|at| star_read(own, at, keyed)).into(),
            is_distinct: false,
            order_by: Vec::new(),
            filter: None,
        }));
    }
    keyed.push(at);
    let key = star_key(at);
    Expression::Identifier(quoted(&key, &key))
}

/// `source`, whose columns are `range` of its FROM's scope `own`, as a source
/// of the same columns that also shows those in `keyed` by their
/// [`star_key`]s: a name two of its columns have stays ambiguous
fn keyed_source(
    source: Expression,
    own: &ScopeTable,
    range: std::ops::Range<usize>,
    keyed: &[usize],
) -> Expression {
    let select = |columns, from, with| SelectStatement {
        columns,
        table_expr: Some(Box::new(from)),
        with,
        ..null_block(
            &Token::new(TokenType::Keyword, "SELECT", Position::default()),
            0,
        )
    };
    let star = Expression::Star(StarExpression {
        token: Token::new(TokenType::Operator, "*", Position::default()),
    });
    let named = |name: &str| ident(name, &name.to_lowercase());
    let rows = named(&star_key(range.start));
    let key = |at: usize| {
        Expression::Identifier(Identifier {
            quoted: true,
            ..named(&star_key(at))
        })
    };
    let own_name = |at: usize| {
        Expression::Aliased(AliasedExpression {
            token: Token::new(TokenType::Keyword, "AS", Position::default()),
            expression: Box::new(key(at)),
            alias: named(bare_name(&own.columns[at])),
        })
    };
    let columns = (range.clone().map(own_name))
        .chain(range.clone().filter(|at| keyed.contains(at)).map(key))
        .collect();
    let with = WithClause {
        token: Token::new(TokenType::Keyword, "WITH", Position::default()),
        ctes: vec![CommonTableExpression {
            token: Token::new(TokenType::Identifier, &*rows.value, Position::default()),
            name: rows.clone(),
            column_names: range.clone().map(|at| named(&star_key(at))).collect(),
            query: Box::new(select(vec![star], source, None)),
            is_recursive: false,
        }],
        is_recursive: false,
    };
    let from = Expression::TableSource(Box::new(SimpleTableSource {
        token: Token::new(TokenType::Identifier, &*rows.value, Position::default()),
        name: rows.clone(),
        alias: None,
        as_of: None,
    }));
    Expression::SubquerySource(Box::new(SubqueryTableSource {
        token: Token::new(TokenType::Punctuator, "(", Position::default()),
        subquery: Box::new(select(columns, from, Some(with))),
        alias: own.table(range.start).0.map(|table| ident(table, table)),
        keeps_names: false,
    }))
}

/// Column `at` of a FROM's scope `own` as the SELECT item a star stands for:
/// as [`star_read`] reads it, under the name the star's run gives it, its own
/// when `bare`
fn star_column(own: &ScopeTable, at: usize, bare: bool, keyed: &mut Vec<usize>) -> Expression {
    let read = star_read(own, at, keyed);
    let shown = match bare {
        true => own.columns[at].clone(),
        false => run_name(own, at),
    };
    match item_name(&read) == shown {
        true => read,
        false => {
            // Matched by a name no key can spell: a star gives ORDER BY and
            // DISTINCT ON no alias to read
            Expression::Aliased(AliasedExpression {
                token: Token::new(TokenType::Identifier, shown.as_str(), Position::default()),
                expression: Box::new(read),
                alias: ident(&shown, &star_key(at)),
            })
        }
    }
}

/// How many values `stmt`'s rows hold over its FROM's scope `own`, a star
/// over a join counting every column of its sides as its run does
pub(super) fn output_width(stmt: &SelectStatement, own: &ScopeTable) -> Result<usize> {
    let mut width = 0;
    for item in &stmt.columns {
        width += match item {
            // A merged pair shows once
            Expression::Star(_) => star_width(own, own.columns.len()),
            Expression::QualifiedStar(star) => qualified_star_columns(star, own)?.count(),
            _ => 1,
        };
    }
    Ok(width)
}

/// The positions in `own` of the columns `star` stands for
pub(super) fn qualified_star_columns(
    star: &QualifiedStarExpression,
    own: &ScopeTable,
) -> Result<Shown> {
    qualified_star_in(star, &[own])
}

pub(super) fn qualified_star_in(
    star: &QualifiedStarExpression,
    scopes: &[&ScopeTable],
) -> Result<Shown> {
    qualified_star_at(star, scopes).map(|(_, columns)| columns)
}

/// [`qualified_star_in`] with the position in `scopes` of the scope that has
/// the star's table
fn qualified_star_at(
    star: &QualifiedStarExpression,
    scopes: &[&ScopeTable],
) -> Result<(usize, Shown)> {
    let qualifier = star.qualifier.to_lowercase();
    scopes
        .iter()
        .enumerate()
        .find_map(|(at, scope)| {
            let (_, start) = scope
                .tables
                .iter()
                .find(|(name, _)| name.as_deref() == Some(qualifier.as_str()))?;
            Some((at, scope.shown(scope.table(*start).1)))
        })
        .ok_or_else(|| Error::invalid_argument(unknown_qualifier(&star.qualifier)))
}

/// The EXISTS block `stmt` over its FROM's scope `own` with each star of a
/// table of the scopes `enclosing` as that many NULLs: its values are the
/// same on every row of one run, so no answer tells them apart. None when
/// it has no such star, or a set operation compares its rows with another's
fn outer_stars_as_nulls(
    stmt: &SelectStatement,
    own: &ScopeTable,
    enclosing: &[&ScopeTable],
) -> Result<Option<SelectStatement>> {
    fn outer<'s>(item: &'s Expression, own: &ScopeTable) -> Option<&'s QualifiedStarExpression> {
        match item {
            Expression::QualifiedStar(star) if qualified_star_columns(star, own).is_err() => {
                Some(star)
            }
            _ => None,
        }
    }
    let outer = |item| outer(item, own);
    if !stmt.set_operations.is_empty() || !stmt.columns.iter().any(|item| outer(item).is_some()) {
        return Ok(None);
    }
    let mut columns = Vec::with_capacity(stmt.columns.len());
    for item in &stmt.columns {
        match outer(item) {
            Some(star) => {
                let width = qualified_star_in(star, enclosing)?.count();
                columns.extend((0..width).map(|_| {
                    Expression::NullLiteral(NullLiteral {
                        token: star.token.clone(),
                    })
                }));
            }
            None => columns.push(item.clone()),
        }
    }
    Ok(Some(SelectStatement {
        columns,
        ..stmt.clone()
    }))
}

/// The names of `view`'s columns, recorded when it was created; a view
/// recorded without them runs once here when it `runs`, which records them,
/// else takes the names its query gives without running it
pub(super) fn view_names(
    executor: &Executor,
    view: &ViewDefinition,
    ctx: &ExecutionContext,
    runs: bool,
) -> Result<Vec<String>> {
    if let Some(columns) = view.columns() {
        return Ok(columns.to_vec());
    }
    if !runs {
        Executor::check_view_depth(ctx)?;
        let plan = executor.parse_view_statement(&view.query)?;
        let Statement::Select(select) = plan.statement.as_ref() else {
            return Err(Error::internal("a view's query is not a SELECT"));
        };
        return executor.statement_names(select, &ctx.with_incremented_view_depth());
    }
    let mut result = executor.execute_view_body(view, ctx)?;
    let columns = result.columns().to_vec();
    result.close()?;
    Ok(columns)
}

/// A reference resolved to a scope of the chain and a column of its table
type Resolved = Option<(usize, usize)>;

/// A block's scope chain, nearest first
pub(super) struct Chain<'a> {
    pub(super) scopes: &'a [&'a ScopeTable],
}

/// An identifier spelled `value`, matched as `lower`
pub(super) fn ident(value: &str, lower: &str) -> Identifier {
    Identifier {
        value: SmartString::from(value),
        value_lower: SmartString::from(lower),
        position: Position::default(),
        quoted: false,
    }
}

impl Chain<'_> {
    /// `id` by the name rules: the nearest scope with that column, or None
    /// for a name the compiler reads as a literal
    pub(super) fn bare(&self, id: &Identifier) -> Result<Resolved> {
        if !id.quoted && matches!(id.value_lower.as_str(), "true" | "false") {
            return Ok(None);
        }
        // A name is a column's whole name, dots and all, before a qualifier's;
        // a rowid is each entry's, a derived table's column of that name too
        let rowid = !id.quoted && is_rowid_name(&id.value_lower);
        for (depth, scope) in self.scopes.iter().enumerate() {
            if rowid {
                // The `_rowid_` columns a chain of USING or NATURAL joins merges
                // are one column, the one at its end; merged keys of two tables
                // stay two identities
                let end = |at: &Option<usize>| match at {
                    Some(at) if is_rowid_name(&scope.lower[*at]) => Some(scope.merged_at(*at)),
                    _ => None,
                };
                let merged = |i: usize, at: &Option<usize>| {
                    end(at).is_some() && scope.rowids[..i].iter().any(|(_, b)| end(b) == end(at))
                };
                let mut rowids = (scope.rowids.iter().enumerate())
                    .filter(|&(i, (_, at))| !merged(i, at))
                    .map(|(_, rowid)| rowid);
                match (rowids.next(), rowids.next()) {
                    (None, _) => continue,
                    // A merged pair of `_rowid_` columns reads as its merge does
                    (Some((_, Some(index))), None) => {
                        let index = match is_rowid_name(&scope.lower[*index]) {
                            true => scope.merged_at(*index),
                            false => *index,
                        };
                        return Ok(Some((depth, index)));
                    }
                    (Some((_, None)), None) => {
                        return Err(Error::ColumnNotFound(id.value.to_string()))
                    }
                    _ => return Err(ambiguous_column(&id.value)),
                }
            }
            let bare = &scope.lower[..scope.bare];
            if let Some(index) = bare.iter().position(|c| *c == id.value_lower) {
                // The columns of one merge are one column, the one it reads
                let read = scope.merged_at(index);
                let rest = (index + 1..scope.bare).filter(|&at| scope.merged_at(at) != read);
                scope.unique(rest, &id.value_lower, &id.value)?;
                return Ok(Some((depth, read)));
            }
        }
        if let Some((qualifier, name)) = split_qualified(&id.value_lower) {
            return self
                .qualified(qualifier, name, id.quoted, &id.value)
                .map(Some);
        }
        Err(Error::ColumnNotFound(id.value.to_string()))
    }

    /// `qualifier.column` in the table of the nearest scope the qualifier names
    fn qualified(
        &self,
        qualifier: &str,
        column: &str,
        quoted: bool,
        spelled: &dyn std::fmt::Display,
    ) -> Result<(usize, usize)> {
        let (depth, start) = self
            .scopes
            .iter()
            .enumerate()
            .find_map(|(depth, scope)| {
                scope
                    .tables
                    .iter()
                    .find(|(name, _)| name.as_deref() == Some(qualifier))
                    .map(|(_, start)| (depth, *start))
            })
            .ok_or_else(|| Error::invalid_argument(unknown_qualifier(qualifier)))?;
        let scope = self.scopes[depth];
        let (_, mut range) = scope.table(start);
        let Some(index) = range.find(|i| scope.lower[*i] == column) else {
            let rowid = (!quoted && is_rowid_name(column))
                .then(|| scope.rowids.iter().find(|(at, _)| *at == start))
                .flatten();
            return match rowid {
                Some((_, Some(index))) => Ok((depth, *index)),
                _ => Err(Error::ColumnNotFound(spelled.to_string())),
            };
        };
        scope.unique(range, column, spelled)?;
        Ok((depth, index))
    }

    pub(super) fn resolve(&self, expr: &Expression) -> Result<Resolved> {
        let read = self.bind_name(expr)?;
        if let Some((depth, index)) = read {
            self.check_read(depth, index)?;
        }
        Ok(read)
    }

    pub(super) fn bind_name(&self, expr: &Expression) -> Result<Resolved> {
        match expr {
            Expression::Identifier(id) => self.bare(id),
            Expression::QualifiedIdentifier(q) => self
                .qualified(
                    &q.qualifier.value_lower,
                    &q.name.value_lower,
                    q.name.quoted,
                    q,
                )
                .map(Some),
            _ => Ok(None),
        }
    }

    pub(super) fn check_read(&self, depth: usize, index: usize) -> Result<()> {
        let scope = self.scopes[depth];
        if scope.returning_hidden == Some(index) {
            return Err(Error::invalid_argument(format!(
                "RETURNING cannot name column '{}': the system versioning of its table keeps it",
                scope.columns[index]
            )));
        }
        Ok(())
    }

    /// The column `index` of the scope at `depth`, bound for the programs
    /// that read that scope's row
    pub(super) fn column(&self, depth: usize, index: usize) -> Expression {
        let name = self.scopes[depth].lower[index].as_str();
        Expression::Column(ColumnRef {
            index: index as u32,
            name: ident(name, name),
        })
    }

    /// The type of the column `expr` is, in whichever scope it binds to
    pub(super) fn column_type(&self, expr: &Expression) -> Result<Option<DataType>> {
        Ok(self
            .resolve(expr)?
            .map(|(depth, index)| self.scopes[depth].types[index])
            .filter(|t| *t != DataType::Null))
    }

    /// What `expr` reads; a scalar subquery counts as reading this row
    pub(super) fn reads(&self, expr: &Expression) -> Result<Reads> {
        match expr {
            Expression::Identifier(_) | Expression::QualifiedIdentifier(_) => {
                Ok(self.resolve(expr)?.map_or(0, |(depth, _)| 1 << depth))
            }
            Expression::ScalarSubquery(_) | Expression::Exists(_) => Ok(1),
            Expression::AllAny(all_any) => Ok(1 | self.reads(&all_any.left)?),
            other => {
                let mut reads = 0;
                for_each_child(other, &mut |child| {
                    reads |= self.reads(child)?;
                    Ok(())
                })?;
                Ok(reads)
            }
        }
    }

    /// `expr`, read wholly from the scope at `depth`, with each reference
    /// spelled as that scope's own column
    pub(super) fn in_scope(&self, expr: &Expression) -> Result<Expression> {
        match self.resolve(expr)? {
            Some((depth, index)) => Ok(self.column(depth, index)),
            None => rebuild(expr, &mut |child| self.in_scope(child)),
        }
    }
}

pub(super) fn mentions_column(expr: &Expression) -> bool {
    match expr {
        Expression::Identifier(_) | Expression::QualifiedIdentifier(_) | Expression::Column(_) => {
            true
        }
        Expression::ScalarSubquery(_) | Expression::Exists(_) | Expression::AllAny(_) => true,
        other => {
            let mut mentions = false;
            let _ = for_each_child(other, &mut |child| {
                mentions |= mentions_column(child);
                Ok(())
            });
            mentions
        }
    }
}

/// Every reference `expr` makes resolves by the name rules; `aliases`
/// are names ORDER BY may use without a column behind them
pub(super) fn check_names(chain: &Chain<'_>, expr: &Expression, aliases: &[&str]) -> Result<()> {
    match expr {
        Expression::Identifier(id) if aliases.contains(&id.value_lower.as_str()) => Ok(()),
        Expression::Identifier(_) | Expression::QualifiedIdentifier(_) => {
            chain.resolve(expr).map(|_| ())
        }
        other => for_each_child(other, &mut |child| check_names(chain, child, aliases)),
    }
}

/// The SELECT alias each column of `stmt`'s projected row has, a star
/// item `star_width` columns wide: none where a column of `columns` has
/// the alias's name, and a repeated alias is its last use
pub(super) fn projected_aliases(
    stmt: &SelectStatement,
    columns: &[String],
    star_width: impl Fn(&Expression) -> usize,
) -> Vec<Option<SmartString>> {
    let alias_map = Executor::build_alias_map_excluding(&stmt.columns, Some(columns));
    let mut names = Vec::with_capacity(stmt.columns.len());
    for item in &stmt.columns {
        match item {
            Expression::Star(_) | Expression::QualifiedStar(_) => {
                names.extend((0..star_width(item)).map(|_| None))
            }
            Expression::Aliased(a) if alias_map.contains_key(a.alias.value_lower.as_str()) => {
                names.push(Some(a.alias.value_lower.clone()))
            }
            _ => names.push(None),
        }
    }
    for at in 0..names.len() {
        let repeated = names[at]
            .as_ref()
            .is_some_and(|name| names[at + 1..].iter().any(|n| n.as_ref() == Some(name)));
        if repeated {
            names[at] = None;
        }
    }
    names
}

/// The columns of a joined row of `width` columns over `scope` a `*` shows:
/// all but each merged pair's right column, as the merge shows the pair
/// once, in its left column's place and as its merged column reads, each
/// row id slot and each hidden column
pub(super) fn star_columns(scope: &ScopeTable, width: usize) -> Vec<usize> {
    (0..width)
        .filter(|&at| star_shows(scope, at))
        .map(|at| scope.merged_at(at))
        .collect()
}

/// How many columns [`star_columns`] gives, counted without them
pub(super) fn star_width(scope: &ScopeTable, width: usize) -> usize {
    (0..width).filter(|&at| star_shows(scope, at)).count()
}

/// Whether a `*` over `scope` shows its column `at`
fn star_shows(scope: &ScopeTable, at: usize) -> bool {
    !(scope.merged.iter()).any(|&(left, right, read)| right == at || (read == at && left != at))
        && (at >= scope.lower.len() || !scope.is_slot(at) && !scope.hidden.contains(&at))
}

/// The SELECT alias each column of a join statement's projected row has,
/// over its joined columns `columns`, a `*` showing `star` of them, as
/// `projected_aliases` gives them
pub(crate) fn joined_aliases(
    stmt: &SelectStatement,
    columns: &[String],
    star: usize,
) -> Vec<Option<SmartString>> {
    projected_aliases(stmt, columns, |item| match item {
        Expression::QualifiedStar(q) => {
            let mut width = 0;
            for_each_qualified_star_column(columns, &q.qualifier, None, |_, _| width += 1);
            width
        }
        _ => star,
    })
}

/// The ORDER BY and DISTINCT ON keys holding subqueries as the blocks
/// rewrote them, and what they read of the projected row: its aliases by
/// position, and each key's columns of it
#[derive(Clone, Copy)]
pub(super) struct KeyReads<'a> {
    pub(super) rewritten: [&'a [Option<Expression>]; 2],
    pub(super) items: &'a [Option<SmartString>],
    pub(super) keys: [&'a [SmallVec<[usize; 2]>]; 2],
}

/// Each ORDER BY and DISTINCT ON key's names as `chain` binds them, over the
/// rows of `columns`: a bare key names a SELECT alias first; inside an
/// expression a column of the same name comes first
pub(super) fn check_key_names(
    stmt: &SelectStatement,
    chain: &Chain<'_>,
    columns: &[String],
) -> Result<()> {
    let aliases: Vec<&str> = stmt
        .columns
        .iter()
        .filter_map(|c| match c {
            Expression::Aliased(a) => Some(a.alias.value_lower.as_str()),
            _ => None,
        })
        .collect();
    let alias_map = Executor::build_alias_map_excluding(&stmt.columns, Some(columns));
    let inner_aliases: Vec<&str> = alias_map.keys().map(String::as_str).collect();
    let keys = stmt
        .order_by
        .iter()
        .map(|ob| &ob.expression)
        .chain(&stmt.distinct_on);
    for key in keys {
        match key {
            Expression::Identifier(id) if aliases.contains(&id.value_lower.as_str()) => {}
            key => check_names(chain, key, &inner_aliases)?,
        }
    }
    Ok(())
}
