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

/// Where a WHERE conjunction sits on a multi-column index: equalities on the
/// leading columns and the bounds on the column after them
pub(super) struct PrefixPlan {
    pub(super) index: Arc<dyn crate::storage::traits::Index>,
    pub(super) prefix: Vec<Value>,
    pub(super) lower: Option<(Value, bool)>,
    pub(super) upper: Option<(Value, bool)>,
}

/// The removed entries an index lookup under a statement view adds to each
/// index answer, read after that answer. A decline sends the lookup to the
/// scan: an answer it marks may lack rows the view sees
pub(crate) struct HistoryProbe<'a> {
    store: &'a VersionStore,
    view: &'a StatementView,
    declined: std::cell::Cell<bool>,
}

impl<'a> HistoryProbe<'a> {
    pub(crate) fn new(store: &'a VersionStore, view: &'a StatementView) -> Self {
        Self {
            store,
            view,
            declined: std::cell::Cell::new(false),
        }
    }

    pub(crate) fn declined(&self) -> bool {
        self.declined.get()
    }

    /// Hands `found` the rows whose key in `index` satisfies `matches` and
    /// left it in a commit the view does not see
    pub(crate) fn add_to(
        &self,
        index: &dyn crate::storage::traits::Index,
        matches: &dyn Fn(&[Value]) -> bool,
        found: &mut dyn FnMut(i64),
    ) {
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::mvcc::removal_history_read_next();
        let mut removals = smallvec::SmallVec::new();
        if !self.store.removals_unseen(self.view, &mut removals) {
            self.declined.set(true);
            return;
        }
        if removals.is_empty() {
            return;
        }
        let Some(identity) = self.store.history_identity(index) else {
            self.declined.set(true);
            return;
        };
        for removals in &removals {
            removals.each_matching(identity, matches, found);
        }
    }

    /// `add_to` into an index answer, kept sorted and unique by row id once
    /// it grows, as the lookup's intersections need
    fn merge(
        &self,
        index: &dyn crate::storage::traits::Index,
        ids: &mut RowIdVec,
        matches: &dyn Fn(&[Value]) -> bool,
    ) {
        let before = ids.len();
        self.add_to(index, matches, &mut |row_id| ids.push(row_id));
        if ids.len() > before {
            ids.sort_unstable();
            ids.dedup();
        }
    }
}

/// Whether a key's first value equals `value`, as the indexes order values
pub(super) fn first_equals(key: &[Value], value: &Value) -> bool {
    key.first()
        .is_some_and(|first| first.cmp(value) == std::cmp::Ordering::Equal)
}

/// The row a search ends at, with its id
type FoundRow = Option<(i64, Row)>;

/// A bound on a column's values with its inclusiveness, None for no bound
type KeyBound<'a> = Option<(&'a Value, bool)>;

/// A multi-column index and, for each of its columns, the position of that
/// column's value in a key
type TupleIndex = (Arc<dyn Index>, SmallVec<[usize; 4]>);

/// Whether `value` lies within the bounds
pub(super) fn within(value: &Value, lower: KeyBound<'_>, upper: KeyBound<'_>) -> bool {
    use std::cmp::Ordering;
    let above = lower.is_none_or(|(bound, inclusive)| match value.cmp(bound) {
        Ordering::Greater => true,
        Ordering::Equal => inclusive,
        Ordering::Less => false,
    });
    let below = upper.is_none_or(|(bound, inclusive)| match value.cmp(bound) {
        Ordering::Less => true,
        Ordering::Equal => inclusive,
        Ordering::Greater => false,
    });
    above && below
}

/// Whether a key's leading values equal `prefix`
fn starts_with(key: &[Value], prefix: &[Value]) -> bool {
    key.len() >= prefix.len()
        && key
            .iter()
            .zip(prefix)
            .all(|(value, wanted)| value.cmp(wanted) == std::cmp::Ordering::Equal)
}

/// The bounds a single comparison sets on a column
fn operator_bounds(operator: crate::core::Operator, value: &Value) -> (KeyBound<'_>, KeyBound<'_>) {
    use crate::core::Operator;
    match operator {
        Operator::Gt => (Some((value, false)), None),
        Operator::Gte => (Some((value, true)), None),
        Operator::Lt => (None, Some((value, false))),
        Operator::Lte => (None, Some((value, true))),
        _ => (Some((value, true)), Some((value, true))),
    }
}

/// The comparisons of an AND tree; false when a leaf is not a comparison
fn collect_conjuncts<'a>(
    expr: &'a dyn Expression,
    out: &mut Vec<(&'a str, crate::core::Operator, &'a Value)>,
) -> bool {
    if let Some(children) = expr.get_and_operands() {
        return children
            .iter()
            .all(|child| collect_conjuncts(child.as_ref(), out));
    }
    match expr.get_comparison_info() {
        Some(leaf) => {
            out.push(leaf);
            true
        }
        None => false,
    }
}

/// The primary key value when `expr` is `pk = <integer>` on a single-column
/// integer PK; anything else takes the general path
pub(crate) fn pk_equality_id(expr: &dyn Expression, schema: &Schema) -> Option<i64> {
    use crate::core::Operator;

    let pk_indices = schema.primary_key_indices();
    if pk_indices.len() != 1 {
        return None;
    }
    let pk_col = &schema.columns[pk_indices[0]];
    let (col_name, operator, value) = expr.get_comparison_info()?;
    if !eq_names(col_name, &pk_col.name) || operator != Operator::Eq {
        return None;
    }
    match value {
        Value::Integer(i) => Some(*i),
        _ => None,
    }
}

/// The primary key value when `expr` is `pk = <integer>` or an AND with
/// such a conjunct: a row's id is its key, so it names at most one row,
/// which the rest of `expr` still judges
pub(crate) fn pk_conjunct_id(expr: &dyn Expression, schema: &Schema) -> Option<i64> {
    match expr.get_and_operands() {
        Some(operands) => operands
            .iter()
            .find_map(|operand| pk_conjunct_id(operand.as_ref(), schema)),
        None => pk_equality_id(expr, schema),
    }
}

/// The row ids a primary key IN list among `scope` names, ascending and
/// once each, a NULL member left out; None without such a list, and with a
/// member that is not an integer, which leaves the list to the scan
pub(crate) fn pk_list_ids(scope: &[&dyn Expression], schema: &Schema) -> Option<RowIdVec> {
    let pk = &schema.columns[schema.pk_column_index()?].name;
    let list = scope.iter().find_map(|c| {
        c.as_any()
            .downcast_ref::<crate::storage::expression::InListExpr>()
            .filter(|list| {
                !list.is_not() && list.get_column_name().is_some_and(|n| eq_names(n, pk))
            })
    })?;
    let mut row_ids = RowIdVec::with_capacity(list.get_values().len());
    for value in list.get_values() {
        match value {
            Value::Integer(id) => row_ids.push(*id),
            Value::Null(_) => {}
            _ => return None,
        }
    }
    row_ids.sort_unstable();
    row_ids.dedup();
    Some(row_ids)
}

/// How an UPDATE or DELETE reaches the hot rows its WHERE names
pub(super) enum WriteAccess<'a> {
    /// The row a primary key equality names, judged by the WHERE again
    Key(i64),
    /// Every key of a primary key index range that is the whole WHERE
    KeyRange(i64, i64),
    /// The rows an index plan gives, each judged by the WHERE again
    Index(&'a IndexPlan),
    /// Every row
    Scan,
}

/// `access`, decided for `where_expr` over a table of `schema`, with the
/// keys a key plan or a primary key range names taken from the WHERE; a
/// plan whose keys it does not hold, or a mixed one, reads every row
pub(super) fn write_access<'a>(
    schema: &Schema,
    access: ScanAccess<'a>,
    where_expr: Option<&dyn Expression>,
) -> WriteAccess<'a> {
    let (ScanAccess::Index(plan), Some(expr)) = (access, where_expr) else {
        return WriteAccess::Scan;
    };
    match plan {
        IndexPlan::Key => pk_conjunct_id(expr, schema).map_or(WriteAccess::Scan, WriteAccess::Key),
        IndexPlan::Read {
            index,
            read: Read::Range,
        } if index.index_type() == IndexType::PrimaryKey => key_range(expr, schema)
            .map_or(WriteAccess::Index(plan), |(low, high)| {
                WriteAccess::KeyRange(low, high)
            }),
        IndexPlan::Mixed(_) => WriteAccess::Scan,
        plan => WriteAccess::Index(plan),
    }
}

/// The keys of a WHERE of comparisons on the primary key alone, row ids all;
/// None when another conjunct joins them, or the range is too wide to list
fn key_range(expr: &dyn Expression, schema: &Schema) -> Option<(i64, i64)> {
    let pk = &schema.columns[schema.pk_column_index()?].name;
    let mut leaves = Vec::new();
    if !collect_conjuncts(expr, &mut leaves)
        || !leaves.iter().all(|(column, _, _)| eq_names(column, pk))
    {
        return None;
    }
    let (start, end) = match resolve_all(
        Domain::Integer,
        leaves.iter().map(|(_, op, value)| (*op, *value)),
    ) {
        Resolved::Key(k) => (k, k),
        Resolved::Range(low, high) => (low, high),
        // No key: a range that lists none
        Resolved::Empty => (1, 0),
        Resolved::Fallback => return None,
    };
    // A wider range is read by the index, so its keys are never all listed
    const MAX_PK_RANGE_SIZE: i64 = 100_000;
    let range_size = end.saturating_sub(start).saturating_add(1);
    (range_size <= MAX_PK_RANGE_SIZE).then_some((start, end))
}

impl MVCCTable {
    /// Try to use an index to filter row IDs
    ///
    /// Returns Some(row_ids) if an index can be used, None otherwise
    /// Returns a pooled RowIdVec for efficient memory reuse.
    #[allow(clippy::only_used_in_recursion)]
    /// Row ids the committed index cannot know about: rows this transaction
    /// inserted or re-keyed. They are handed to the caller unfiltered, so the
    /// expression runs exactly once, in the caller's own per-id handling, as
    /// it does for rows the index returned.
    /// An equality `plan` reads takes only the rows whose keys match it
    pub(super) fn local_ids_missing_from(
        &self,
        plan: &IndexPlan,
        expr: &dyn Expression,
        indexed: &[i64],
    ) -> Vec<i64> {
        let txn_versions = self.local();
        if !txn_versions.has_local_changes() {
            return Vec::new();
        }
        let present: I64Set = indexed.iter().copied().collect();
        let mut scope = SmallVec::new();
        index_plan::conjuncts(expr, &self.cached_schema, &mut scope);
        let ids: Vec<i64> = match self.local_keyed(&txn_versions, plan, &scope) {
            Some(keyed) => keyed
                .into_iter()
                .filter(|row_id| !present.contains(*row_id))
                .collect(),
            None => txn_versions
                .iter_local()
                .filter(|(row_id, version)| !version.is_deleted() && !present.contains(*row_id))
                .map(|(row_id, _)| row_id)
                .collect(),
        };
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::mvcc::local_rows_add(ids.len());
        ids
    }

    /// The transaction's rows `plan` may name for the conjuncts in `scope`,
    /// by their keys; None when the plan is not equalities the keys answer
    fn local_keyed(
        &self,
        local: &LocalRows<'_>,
        plan: &IndexPlan,
        scope: &[&dyn Expression],
    ) -> Option<Vec<i64>> {
        use crate::core::Operator;
        let schema = &*self.cached_schema;
        // A value of another type than the column's is compared converted,
        // which the keys' hashes are not
        let keyed = |column: i32, value: &Value| {
            let held = schema.columns.get(column as usize)?.data_type;
            let asked = value.data_type();
            let numeric = |t: DataType| matches!(t, DataType::Integer | DataType::Float);
            (value.is_null()
                || asked == held
                    && matches!(
                        held,
                        DataType::Integer
                            | DataType::Float
                            | DataType::Text
                            | DataType::Boolean
                            | DataType::Timestamp
                    )
                || numeric(asked) && numeric(held))
            .then_some(())
        };
        let equal = |column: i32| {
            let name = schema.columns.get(column as usize)?.name.as_str();
            scope.iter().find_map(|c| match c.get_comparison_info() {
                Some((n, Operator::Eq, value)) if eq_names(n, name) => Some(value),
                _ => None,
            })
        };
        match plan {
            IndexPlan::Read {
                index,
                read: Read::Equal,
            } => {
                let column = *index.column_ids().first()?;
                let value = equal(column)?;
                keyed(column, value)?;
                local.keyed(self.layout, &[column], &[value])
            }
            IndexPlan::Read {
                index,
                read: Read::In,
            } => {
                let column = *index.column_ids().first()?;
                let name = schema.columns.get(column as usize)?.name.as_str();
                let list = scope.iter().find_map(|c| {
                    c.as_any()
                        .downcast_ref::<crate::storage::expression::InListExpr>()
                        .filter(|list| {
                            !list.is_not()
                                && list.get_column_name().is_some_and(|n| eq_names(n, name))
                        })
                })?;
                let mut rows = Vec::new();
                for value in list.get_values() {
                    keyed(column, value)?;
                    rows.extend(local.keyed(self.layout, &[column], &[value])?);
                }
                rows.sort_unstable();
                rows.dedup();
                Some(rows)
            }
            IndexPlan::Prefix {
                index,
                equal: count,
                ranged: false,
            } if *count == index.column_ids().len() => {
                let columns = index.column_ids();
                let mut values = SmallVec::<[&Value; 4]>::new();
                for &column in columns {
                    let value = equal(column)?;
                    keyed(column, value)?;
                    values.push(value);
                }
                local.keyed(self.layout, columns, &values)
            }
            // Every read narrows the rows: any one's keys hold them all
            IndexPlan::Intersect(reads) => reads
                .iter()
                .find_map(|read| self.local_keyed(local, read, scope)),
            IndexPlan::Union(reads) => scope
                .iter()
                .filter(|c| c.get_or_operands().is_some())
                .find_map(|&or| {
                    let mut operands = SmallVec::new();
                    index_plan::disjuncts(or, schema, &mut operands);
                    if operands.len() != reads.len() {
                        return None;
                    }
                    let mut rows = Vec::new();
                    for (read, &operand) in reads.iter().zip(&operands) {
                        let mut scope = SmallVec::new();
                        index_plan::conjuncts(operand, schema, &mut scope);
                        rows.extend(self.local_keyed(local, read, &scope)?);
                    }
                    rows.sort_unstable();
                    rows.dedup();
                    Some(rows)
                }),
            _ => None,
        }
    }

    /// The keys a `top_k_walk` plan, `walk`, walks for `expr`: the prefix
    /// its equalities give and the bounds on the walked column; a walk of a
    /// column's own index starts past the NULL keys. None when a key is NULL
    pub(super) fn walk_keys(&self, walk: &IndexPlan, expr: &dyn Expression) -> Option<PrefixPlan> {
        use crate::core::Operator;
        let mut leaves = Vec::new();
        if !collect_conjuncts(expr, &mut leaves) {
            return None;
        }
        let (index, equal) = match walk {
            IndexPlan::Prefix { index, equal, .. } => (index, *equal),
            IndexPlan::Read { index, .. } => (index, 0),
            _ => return None,
        };
        let columns = index.column_names();
        let mut prefix = Vec::with_capacity(equal);
        for column in &columns[..equal] {
            let (_, _, value) = leaves.iter().find(|(name, op, value)| {
                *op == Operator::Eq && !value.is_null() && eq_names(name, column)
            })?;
            prefix.push((*value).clone());
        }
        let walked = columns.get(equal)?;
        let mut lower = None;
        let mut upper = None;
        for (name, op, value) in &leaves {
            if !eq_names(name, walked) {
                continue;
            }
            if value.is_null() {
                return None;
            }
            match op {
                Operator::Gt => lower = Some(((*value).clone(), false)),
                Operator::Gte => lower = Some(((*value).clone(), true)),
                Operator::Lt => upper = Some(((*value).clone(), false)),
                Operator::Lte => upper = Some(((*value).clone(), true)),
                _ => {}
            }
        }
        if equal == 0 {
            lower = lower.or(Some((Value::Null(DataType::Null), false)));
        }
        Some(PrefixPlan {
            index: Arc::clone(index),
            prefix,
            lower,
            upper,
        })
    }

    /// The ids `plan` reads for `expr`; an index read only while it names
    /// every committed row the reader sees: no snapshot older than the
    /// index, no change meanwhile the epoch or, under a view, the removal
    /// history does not cover. Every caller reads the rows through its
    /// snapshot, adds its own rows and applies `expr` again
    pub(super) fn read_indexes(&self, plan: &IndexPlan, expr: &dyn Expression) -> Option<RowIdVec> {
        if plan.names_keys() {
            return self.read_plan(plan, expr, None);
        }
        self.while_indexes_hold(|history| self.read_plan(plan, expr, history))
    }

    /// What `read` gives of the indexes, under the rule of
    /// [`Self::read_indexes`]
    fn while_indexes_hold<T>(
        &self,
        read: impl FnOnce(Option<&HistoryProbe<'_>>) -> Option<T>,
    ) -> Option<T> {
        let epoch = self.committed_candidate_epoch()?;
        let history = self
            .view
            .as_ref()
            .map(|view| HistoryProbe::new(&self.version_store, view));
        let answer = read(history.as_ref())?;
        if history.as_ref().is_some_and(HistoryProbe::declined)
            || self.committed_candidate_epoch() != Some(epoch)
        {
            return None;
        }
        #[cfg(feature = "test-failpoints")]
        if history.is_some() {
            crate::storage::failpoints::mvcc::view_index_lookup_answered();
        }
        Some(answer)
    }

    /// The ids, in order, among which `index` leaves the first row past the
    /// time of `asks`, and the row that answers when none of them does: of a
    /// key with many ids only those between two of its bounds are read. None
    /// when the index does not answer so
    pub(super) fn ids_around_time(
        &self,
        index: &dyn Index,
        asks: &KeyPast,
        deadline: Deadline,
    ) -> Result<Option<(RowIdVec, FoundRow)>> {
        let key = Value::Integer(asks.key.1);
        let read = |history: Option<&HistoryProbe<'_>>| {
            let mut ids = RowIdVec::new();
            let mut past = None;
            if index.equal_ids_or_bounds(&key, &mut ids)? {
                let (before, first) = match self.search_past(asks, &ids, deadline) {
                    Ok(found) => found,
                    Err(error) => return Some(Err(error)),
                };
                #[cfg(feature = "test-failpoints")]
                crate::storage::failpoints::mvcc::hot_index_ids_add(ids.len());
                ids.clear();
                let end = first.as_ref().map(|(id, _)| *id);
                #[cfg(feature = "test-failpoints")]
                crate::storage::failpoints::mvcc::key_page_read_next();
                index.equal_ids_between(&key, before, end, &mut ids);
                past = first;
            }
            #[cfg(feature = "test-failpoints")]
            crate::storage::failpoints::mvcc::hot_index_ids_add(ids.len());
            if let Some(history) = history {
                history.merge(index, &mut ids, &|stored| first_equals(stored, &key));
            }
            if let Some((end, _)) = &past {
                let kept = ids.partition_point(|id| id < end);
                ids.truncate(kept);
            }
            Some(Ok((ids, past)))
        };
        self.while_indexes_hold(read).transpose()
    }

    /// The first row past the time of `asks` among those `ids` names, which
    /// are in order, and the last id seen of a row that is not past it
    pub(super) fn search_past(
        &self,
        asks: &KeyPast,
        ids: &[i64],
        deadline: Deadline,
    ) -> Result<(Option<i64>, FoundRow)> {
        let schema = &self.cached_schema;
        let (mut low, mut high) = (0, ids.len());
        let (mut before, mut found) = (None, None);
        while low < high {
            // The first row at or after the middle that this read sees
            let mid = low + (high - low) / 2;
            let mut seen = None;
            for (at, &id) in ids.iter().enumerate().take(high).skip(mid) {
                deadline.charge(DeadlineSite::StorageRead, 1)?;
                #[cfg(any(test, feature = "test-failpoints"))]
                crate::storage::failpoints::volume::key_version_asked();
                let version = self.version_store.get_visible_version(id, self.reader());
                if let Some(version) = version.filter(|version| !version.is_deleted()) {
                    let row = self.normalize_row_to_schema(version.data, schema);
                    if asks.has_key(&row) {
                        seen = Some((at, id, row));
                        break;
                    }
                }
            }
            match seen {
                Some((at, id, row)) if !asks.is_past(&row) => {
                    before = Some(id);
                    low = at + 1;
                }
                Some((_, id, row)) => {
                    found = Some((id, row));
                    high = mid;
                }
                None => high = mid,
            }
        }
        Ok((before, found))
    }

    /// The ids `plan` reads for `expr`, each read taking its values from
    /// `expr`'s conjuncts; None when a read the answer needs cannot answer,
    /// which leaves the rows to the scan
    fn read_plan(
        &self,
        plan: &IndexPlan,
        expr: &dyn Expression,
        history: Option<&HistoryProbe<'_>>,
    ) -> Option<RowIdVec> {
        let mut scope = SmallVec::new();
        index_plan::conjuncts(expr, &self.cached_schema, &mut scope);
        self.read_scope(plan, &scope, history)
    }

    fn read_scope(
        &self,
        plan: &IndexPlan,
        scope: &[&dyn Expression],
        history: Option<&HistoryProbe<'_>>,
    ) -> Option<RowIdVec> {
        use crate::core::Operator;
        let schema = &*self.cached_schema;
        match plan {
            IndexPlan::Key => {
                let pk = &schema.columns[schema.pk_column_index()?].name;
                let id = scope.iter().find_map(|c| match c.get_comparison_info() {
                    Some((column, Operator::Eq, Value::Integer(id))) if eq_names(column, pk) => {
                        Some(*id)
                    }
                    _ => None,
                })?;
                let mut row_ids = RowIdVec::new();
                row_ids.push(id);
                Some(row_ids)
            }
            IndexPlan::Keys => pk_list_ids(scope, schema),
            // An unindexed operand leaves the rows to a scan
            IndexPlan::Mixed(_) => None,
            IndexPlan::Read { index, read } => {
                let row_ids = self.read_column(&**index, *read, scope, history);
                #[cfg(feature = "test-failpoints")]
                crate::storage::failpoints::mvcc::hot_index_ids_add(
                    row_ids.as_ref().map_or(0, |ids| ids.len()),
                );
                row_ids
            }
            IndexPlan::Prefix {
                index,
                equal,
                ranged,
            } => {
                let row_ids = self.read_prefix(&**index, *equal, *ranged, scope, history);
                #[cfg(feature = "test-failpoints")]
                crate::storage::failpoints::mvcc::hot_index_ids_add(
                    row_ids.as_ref().map_or(0, |ids| ids.len()),
                );
                row_ids
            }
            IndexPlan::Intersect(reads) => self.read_fewest_first(reads, scope, history),
            // Any OR of the scope the reads answer, operand by operand
            IndexPlan::Union(reads) => scope
                .iter()
                .filter(|c| c.get_or_operands().is_some())
                .find_map(|&or| {
                    let mut operands = SmallVec::new();
                    index_plan::disjuncts(or, schema, &mut operands);
                    if operands.len() != reads.len() {
                        return None;
                    }
                    let answers: Option<Vec<RowIdVec>> = reads
                        .iter()
                        .zip(&operands)
                        .map(|(read, &operand)| {
                            let mut scope = SmallVec::new();
                            index_plan::conjuncts(operand, schema, &mut scope);
                            self.read_scope(read, &scope, history)
                        })
                        .collect();
                    answers.map(union_ids)
                }),
        }
    }

    /// The ids every read of an intersection names, read from the one whose
    /// keys hold the fewest ids: a further key read counted at more than
    /// `NARROWS` times the ids held so far is not read, nor a range holding
    /// more than them, whose count walks about as far as its read; their
    /// conjuncts are left to the WHERE every caller applies again to the
    /// rows. A read that cannot count is read
    fn read_fewest_first(
        &self,
        reads: &[IndexPlan],
        scope: &[&dyn Expression],
        history: Option<&HistoryProbe<'_>>,
    ) -> Option<RowIdVec> {
        // Equalities count in one lookup each, so they set the cap a range's
        // walk stops at
        let mut counted: SmallVec<[(usize, usize, bool); 4]> = SmallVec::new();
        let mut fewest = usize::MAX;
        for ranged in [false, true] {
            for (at, read) in reads.iter().enumerate() {
                let IndexPlan::Read { index, read: how } = read else {
                    if !ranged {
                        counted.push((usize::MAX, at, false));
                    }
                    continue;
                };
                if matches!(how, Read::Range | Read::LikePrefix { .. } | Read::NotEqual) != ranged {
                    continue;
                }
                let cap = if ranged { fewest } else { usize::MAX };
                let count = count_column(&**index, *how, scope, cap).unwrap_or(usize::MAX);
                fewest = fewest.min(count);
                counted.push((count, at, ranged));
            }
        }
        counted.sort_unstable();
        let mut held: Option<RowIdVec> = None;
        for (count, at, ranged) in counted {
            if let Some(ids) = &held {
                let most = if ranged { 1 } else { NARROWS };
                if ids.is_empty() {
                    break;
                }
                if count != usize::MAX && count > ids.len().saturating_mul(most) {
                    continue;
                }
            }
            let Some(ids) = self.read_scope(&reads[at], scope, history) else {
                continue;
            };
            held = Some(match held {
                Some(held) => intersect_ids(vec![held, ids]),
                None => ids,
            });
        }
        held
    }

    /// The ids `index` gives for its column's conjuncts in `scope`, read as
    /// `read` says
    fn read_column(
        &self,
        index: &dyn Index,
        read: Read,
        scope: &[&dyn Expression],
        history: Option<&HistoryProbe<'_>>,
    ) -> Option<RowIdVec> {
        use crate::core::Operator;
        let column = index.column_names()[0].as_str();
        let named = |name: &str| eq_names(name, column);
        match read {
            Read::Equal => {
                let value = equal_value(column, scope)?;
                self.query_index_with_operator(index, Operator::Eq, value, history)
            }
            Read::In => {
                let values = in_members(column, scope)?;
                let mut row_ids = index.get_row_ids_in(values);
                let probed = row_ids.len();
                if let Some(history) = history {
                    history.add_to(
                        index,
                        &|key| values.iter().any(|value| first_equals(key, value)),
                        &mut |row_id| row_ids.push(row_id),
                    );
                }
                // The index names each row once; a row kept in the
                // history may be named again, and the rows keep their order
                if row_ids.len() > probed {
                    let mut seen =
                        KeySet::with_capacity_and_hasher(row_ids.len(), Default::default());
                    row_ids.retain(|id| seen.insert(*id));
                }
                Some(row_ids)
            }
            Read::LikePrefix { .. } => {
                let (prefix, end) = scope.iter().find_map(|c| match c.get_like_prefix_info() {
                    Some((name, prefix, false)) if named(name) => {
                        let end = crate::core::pattern::Pattern::prefix_range_end(&prefix)?;
                        Some((prefix, end))
                    }
                    _ => None,
                })?;
                let (min, max) = (Value::text(&prefix), Value::text(&end));
                let entries = index
                    .find_range(
                        std::slice::from_ref(&min),
                        std::slice::from_ref(&max),
                        true,
                        false,
                    )
                    .ok()?;
                let mut row_ids = RowIdVec::with_capacity(entries.len());
                for entry in entries {
                    row_ids.push(entry.row_id);
                }
                if let Some(history) = history {
                    history.merge(index, &mut row_ids, &|key| {
                        key.first().is_some_and(|first| {
                            within(first, Some((&min, true)), Some((&max, false)))
                        })
                    });
                }
                Some(row_ids)
            }
            Read::Range => match column_bounds(column, scope) {
                (Some((min, min_inclusive)), Some((max, max_inclusive))) => {
                    let mut row_ids = index.get_row_ids_in_range(
                        std::slice::from_ref(min),
                        std::slice::from_ref(max),
                        min_inclusive,
                        max_inclusive,
                    );
                    if let Some(history) = history {
                        history.merge(index, &mut row_ids, &|key| {
                            key.first().is_some_and(|first| {
                                within(
                                    first,
                                    Some((min, min_inclusive)),
                                    Some((max, max_inclusive)),
                                )
                            })
                        });
                    }
                    Some(row_ids)
                }
                (Some((value, inclusive)), None) => {
                    let operator = if inclusive {
                        Operator::Gte
                    } else {
                        Operator::Gt
                    };
                    self.query_index_with_operator(index, operator, value, history)
                }
                (None, Some((value, inclusive))) => {
                    let operator = if inclusive {
                        Operator::Lte
                    } else {
                        Operator::Lt
                    };
                    self.query_index_with_operator(index, operator, value, history)
                }
                (None, None) => None,
            },
            // The two ranges are read only while the value holds at least
            // as many rows: past that a scan reads fewer
            Read::NotEqual => {
                use std::ops::Bound;
                let value = apart_value(column, scope).filter(|v| !v.is_null())?;
                let held = index.count_capped(
                    Bound::Included(value),
                    Bound::Included(value),
                    usize::MAX,
                )?;
                if apart_count(index, value, held)? > held {
                    return None;
                }
                let below = self.query_index_with_operator(index, Operator::Lt, value, history)?;
                let above = self.query_index_with_operator(index, Operator::Gt, value, history)?;
                Some(union_ids(vec![below, above]))
            }
        }
    }

    /// The ids a multi-column index gives for equalities on its first
    /// `equal` columns and, when `ranged`, the bounds on the next one
    fn read_prefix(
        &self,
        index: &dyn Index,
        equal: usize,
        ranged: bool,
        scope: &[&dyn Expression],
        history: Option<&HistoryProbe<'_>>,
    ) -> Option<RowIdVec> {
        use crate::core::Operator;
        let columns = index.column_names();
        let mut values: Vec<Value> = Vec::with_capacity(equal + 1);
        for column in &columns[..equal] {
            let value = scope.iter().find_map(|c| match c.get_comparison_info() {
                Some((name, Operator::Eq, value)) if eq_names(name, column) => Some(value),
                _ => None,
            })?;
            values.push(value.clone());
        }
        let bounds = match ranged {
            true => column_bounds(&columns[equal], scope),
            false => (None, None),
        };
        let mut row_ids = match bounds {
            (lower, Some((max, max_inclusive))) => {
                let mut min_key = values.clone();
                let mut max_key = values.clone();
                let min_inclusive = match lower {
                    Some((min, inclusive)) => {
                        min_key.push(min.clone());
                        inclusive
                    }
                    None => true,
                };
                max_key.push(max.clone());
                match index.find_range(&min_key, &max_key, min_inclusive, max_inclusive) {
                    Ok(entries) => entries.into_iter().map(|entry| entry.row_id).collect(),
                    Err(_) => index.get_row_ids_equal(&values),
                }
            }
            _ => index.get_row_ids_equal(&values),
        };
        // The prefix's removed rows cover the trailing range's too
        if let Some(history) = history {
            history.merge(index, &mut row_ids, &|key| starts_with(key, &values));
        }
        Some(row_ids)
    }
}

/// The bounds `scope`'s comparisons and BETWEENs set on `column`, the last
/// one on each side kept
pub(super) fn column_bounds<'a>(
    column: &str,
    scope: &[&'a dyn Expression],
) -> (KeyBound<'a>, KeyBound<'a>) {
    use crate::core::Operator;
    let mut bounds = (None, None);
    let mut bound = |operator: Operator, value: &'a Value| match operator {
        Operator::Gt => bounds.0 = Some((value, false)),
        Operator::Gte => bounds.0 = Some((value, true)),
        Operator::Lt => bounds.1 = Some((value, false)),
        Operator::Lte => bounds.1 = Some((value, true)),
        _ => {}
    };
    for &conjunct in scope {
        if let Some((name, operator, value)) = conjunct.get_comparison_info() {
            if eq_names(name, column) {
                bound(operator, value);
            }
        } else if let Some(between) = conjunct
            .as_any()
            .downcast_ref::<crate::storage::expression::BetweenExpr>()
            .filter(|b| b.get_column_name().is_some_and(|n| eq_names(n, column)))
        {
            for (_, operator, value) in between.collect_comparisons() {
                bound(operator, value);
            }
        }
    }
    bounds
}

/// How many times the ids held so far a further read of an intersection may
/// name and still be read
const NARROWS: usize = 4;

/// How many ids `index` holds for its column's conjuncts in `scope`, read as
/// `read` says, counted no further than `max`; None when it cannot count
pub(super) fn count_column(
    index: &dyn Index,
    read: Read,
    scope: &[&dyn Expression],
    max: usize,
) -> Option<usize> {
    use std::ops::Bound;
    let column = index.column_names()[0].as_str();
    fn bound(side: KeyBound<'_>) -> std::ops::Bound<&Value> {
        match side {
            Some((value, true)) => std::ops::Bound::Included(value),
            Some((value, false)) => std::ops::Bound::Excluded(value),
            None => std::ops::Bound::Unbounded,
        }
    }
    match read {
        Read::Equal => {
            let value = equal_value(column, scope)?;
            index.count_capped(Bound::Included(value), Bound::Included(value), max)
        }
        Read::In => {
            let mut total = 0usize;
            for value in in_members(column, scope)? {
                let left = max.saturating_sub(total);
                total +=
                    index.count_capped(Bound::Included(value), Bound::Included(value), left)?;
                if total > max {
                    break;
                }
            }
            Some(total.min(max.saturating_add(1)))
        }
        Read::Range => match column_bounds(column, scope) {
            (None, None) => None,
            (lower, upper) => index.count_capped(bound(lower), bound(upper), max),
        },
        Read::LikePrefix { .. } => None,
        // Counted no further than the value's own rows, the most a read of
        // the two ranges takes; a run that would not take them is not counted
        Read::NotEqual => {
            let value = apart_value(column, scope).filter(|v| !v.is_null())?;
            let held = index.count_capped(Bound::Included(value), Bound::Included(value), max)?;
            let apart = apart_count(index, value, held.min(max))?;
            (apart <= held).then_some(apart)
        }
    }
}

/// How many ids `index` holds on either side of `value`, NULL keys left
/// out, counted no further than `max`
fn apart_count(index: &dyn Index, value: &Value, max: usize) -> Option<usize> {
    use std::ops::Bound;
    let below = index.count_capped(Bound::Unbounded, Bound::Excluded(value), max)?;
    let left = max.saturating_sub(below);
    let above = index.count_capped(Bound::Excluded(value), Bound::Unbounded, left)?;
    Some((below + above).min(max.saturating_add(1)))
}

/// The value `scope` compares `column` not equal to
fn apart_value<'a>(column: &str, scope: &[&'a dyn Expression]) -> Option<&'a Value> {
    scope.iter().find_map(|c| match c.get_comparison_info() {
        Some((name, crate::core::Operator::Ne, value)) if eq_names(name, column) => Some(value),
        _ => None,
    })
}

/// The value `scope` compares `column` equal to
fn equal_value<'a>(column: &str, scope: &[&'a dyn Expression]) -> Option<&'a Value> {
    scope.iter().find_map(|c| match c.get_comparison_info() {
        Some((name, crate::core::Operator::Eq, value)) if eq_names(name, column) => Some(value),
        _ => None,
    })
}

/// The members of `scope`'s IN list on `column`
fn in_members<'a>(column: &str, scope: &[&'a dyn Expression]) -> Option<&'a [Value]> {
    scope.iter().find_map(|c| {
        c.as_any()
            .downcast_ref::<crate::storage::expression::InListExpr>()
            .filter(|list| {
                !list.is_not() && list.get_column_name().is_some_and(|n| eq_names(n, column))
            })
            .map(|list| list.get_values())
    })
}

/// The ids every answer names
fn intersect_ids(mut answers: Vec<RowIdVec>) -> RowIdVec {
    if answers.len() == 1 {
        return answers.swap_remove(0);
    }
    // Bitset intersection: build a bitset from the larger list for O(1) lookups,
    // then retain only matching elements from the smaller list.
    // Cap at MAX_BITSET_WORDS (~1MB) to prevent OOM with large/sparse row IDs.
    // Negative row IDs skip the bitset path (id as usize wraps).
    const MAX_BITSET_WORDS: usize = 131_072;
    answers.sort_by_key(|v| v.len());
    let mut result = answers.swap_remove(0); // smallest
    for other in &answers {
        let mut max_id = 0i64;
        let mut min_id = 0i64;
        for &id in other.iter() {
            if id > max_id {
                max_id = id;
            }
            if id < min_id {
                min_id = id;
            }
        }
        let num_words = (max_id as usize / 64) + 1;
        if min_id >= 0 && num_words <= MAX_BITSET_WORDS {
            // Fast bitset path
            let mut bits = vec![0u64; num_words];
            for &id in other.iter() {
                let idx = id as usize;
                bits[idx / 64] |= 1u64 << (idx % 64);
            }
            result.retain(|id| {
                let idx = *id as usize;
                idx < num_words * 64 && (bits[idx / 64] & (1u64 << (idx % 64))) != 0
            });
        } else {
            // Fallback: I64Set-based intersection for large/sparse row IDs
            let mut set = I64Set::with_capacity(other.len());
            let mut has_i64_min = false;
            for &id in other.iter() {
                if id == i64::MIN {
                    has_i64_min = true;
                } else {
                    set.insert(id);
                }
            }
            result.retain(|id| {
                if *id == i64::MIN {
                    has_i64_min
                } else {
                    set.contains(*id)
                }
            });
        }
        if result.is_empty() {
            break;
        }
    }
    result
}

/// The ids any answer names, each once
fn union_ids(answers: Vec<RowIdVec>) -> RowIdVec {
    let mut answers = answers;
    if answers.len() == 1 {
        return answers.swap_remove(0);
    }
    // Bitset union: build a bitset for deduplication, collect unique row IDs
    // Cap at 131072 words (~1MB) to prevent OOM with large/sparse row IDs.
    // Negative row IDs (from user-specified PKs) cannot use the bitset path
    // because `id as usize` wraps to a huge value.
    const MAX_BITSET_WORDS: usize = 131_072;
    let mut max_id = 0i64;
    let mut min_id = 0i64;
    for ids in &answers {
        for &id in ids.iter() {
            if id > max_id {
                max_id = id;
            }
            if id < min_id {
                min_id = id;
            }
        }
    }
    let num_words = (max_id as usize / 64) + 1;
    let total_len: usize = answers.iter().map(|v| v.len()).sum();
    let mut result = RowIdVec::with_capacity(total_len);
    if min_id >= 0 && num_words <= MAX_BITSET_WORDS {
        // Fast bitset path
        let mut bits = vec![0u64; num_words];
        for ids in &answers {
            for &id in ids.iter() {
                let idx = id as usize;
                let word = idx / 64;
                let mask = 1u64 << (idx % 64);
                if (bits[word] & mask) == 0 {
                    bits[word] |= mask;
                    result.push(id);
                }
            }
        }
    } else {
        // Fallback: I64Set-based union for large/sparse row IDs
        let mut seen = I64Set::with_capacity(total_len);
        let mut has_i64_min = false;
        for ids in &answers {
            for &id in ids.iter() {
                if id == i64::MIN {
                    if !has_i64_min {
                        has_i64_min = true;
                        result.push(id);
                    }
                } else if seen.insert(id) {
                    result.push(id);
                }
            }
        }
    }
    result
}

impl MVCCTable {
    /// Query an index with a specific operator
    /// Returns a pooled RowIdVec for efficient memory reuse.
    fn query_index_with_operator(
        &self,
        index: &dyn crate::storage::traits::Index,
        operator: crate::core::Operator,
        value: &Value,
        history: Option<&HistoryProbe<'_>>,
    ) -> Option<RowIdVec> {
        use crate::core::Operator;

        match operator {
            Operator::Eq => {
                let mut row_ids = index.get_row_ids_equal(std::slice::from_ref(value));
                if let Some(history) = history {
                    history.merge(index, &mut row_ids, &|key| first_equals(key, value));
                }
                Some(row_ids)
            }
            Operator::Gt | Operator::Gte | Operator::Lt | Operator::Lte => {
                let mut row_ids = RowIdVec::new();
                if !index.get_row_ids_with_operator_into(operator, value, &mut row_ids) {
                    return None;
                }
                if let Some(history) = history {
                    let (lower, upper) = operator_bounds(operator, value);
                    history.merge(index, &mut row_ids, &|key| {
                        key.first().is_some_and(|first| within(first, lower, upper))
                    });
                }
                Some(row_ids)
            }
            _ => None,
        }
    }
}

/// `key` as `index`, on `column` of `schema`, matches it: as it is for a
/// B-tree, in the column's type for an index matching stored values
/// exactly; `Err(())` when no stored value equals it, None when the types
/// do not meet or the index matches no key so
fn stored_key<'k>(
    index: &dyn Index,
    schema: &Schema,
    column: &str,
    key: &'k Value,
) -> Option<std::result::Result<std::borrow::Cow<'k, Value>, ()>> {
    use std::borrow::Cow;
    match index.index_type() {
        IndexType::BTree => Some(Ok(Cow::Borrowed(key))),
        IndexType::Hash | IndexType::Bitmap | IndexType::PrimaryKey => {
            let data_type = schema
                .columns
                .iter()
                .find(|c| eq_names(&c.name_lower, column))
                .map(|c| c.data_type)?;
            Some(match (data_type, key) {
                (DataType::Integer, Value::Float(f)) => crate::core::value::lossless_float_key(*f)
                    .map(|i| Cow::Owned(Value::Integer(i)))
                    .ok_or(()),
                (DataType::Float, Value::Integer(i)) => {
                    crate::core::value::lossless_f64_from_i64(*i)
                        .map(|f| Cow::Owned(Value::Float(f)))
                        .ok_or(())
                }
                (data_type, key) if key.data_type() == data_type => Ok(Cow::Borrowed(key)),
                _ => return None,
            })
        }
        _ => None,
    }
}

/// How many ids `index`, on `column` of `schema`, holds for `key`, counted
/// without copying one and no further than `max`; None when it cannot count
pub(crate) fn index_equality_count(
    index: &dyn Index,
    schema: &Schema,
    column: &str,
    key: &Value,
    max: usize,
) -> Option<usize> {
    use std::ops::Bound;
    match stored_key(index, schema, column, key)? {
        Ok(stored) => index.count_capped(Bound::Included(&stored), Bound::Included(&stored), max),
        Err(()) => Some(0),
    }
}

/// The ids `index`, on `column` of `schema`, itself holds for `key`, under
/// `equality_candidates`'s cap
pub(crate) fn index_equality_candidates(
    index: &dyn Index,
    schema: &Schema,
    column: &str,
    key: &Value,
    max: usize,
    out: &mut Vec<i64>,
) -> Result<Option<crate::storage::traits::CappedEqual>> {
    match index.index_type() {
        IndexType::BTree => {
            #[cfg(feature = "test-failpoints")]
            let start = out.len();
            let found = index.get_row_ids_equal_capped_into(std::slice::from_ref(key), max, out);
            #[cfg(feature = "test-failpoints")]
            crate::storage::failpoints::mvcc::equality_candidate_ids_copied(out.len() - start);
            Ok(found)
        }
        IndexType::Hash | IndexType::Bitmap | IndexType::PrimaryKey => {
            // These match the stored value exactly, so the key takes the column's type
            let stored = match stored_key(index, schema, column, key) {
                Some(Ok(stored)) => stored,
                Some(Err(())) => return Ok(Some(crate::storage::traits::CappedEqual::Copied)),
                None => return Ok(None),
            };
            // An index that caps before it copies answers here
            let stored = std::slice::from_ref(&*stored);
            let start = out.len();
            if let Some(found) = index.get_row_ids_equal_capped_into(stored, max, out) {
                #[cfg(feature = "test-failpoints")]
                crate::storage::failpoints::mvcc::equality_candidate_ids_copied(out.len() - start);
                return Ok(Some(found));
            }
            index.get_row_ids_equal_into(stored, out);
            #[cfg(feature = "test-failpoints")]
            crate::storage::failpoints::mvcc::equality_candidate_ids_copied(out.len() - start);
            if out.len() - start > max {
                out.truncate(start);
                return Ok(Some(crate::storage::traits::CappedEqual::OverCap));
            }
            Ok(Some(crate::storage::traits::CappedEqual::Copied))
        }
        _ => Ok(None),
    }
}

impl MVCCTable {
    /// The multi-column index over exactly `columns`, with the position in
    /// a key over `columns` of each of its own columns
    pub(super) fn tuple_index(&self, columns: &[&str]) -> Option<TupleIndex> {
        self.version_store
            .get_all_indexes()
            .into_iter()
            .find_map(|index| {
                let names = index.column_names();
                if index.index_type() != IndexType::MultiColumn || names.len() != columns.len() {
                    return None;
                }
                let order = (names.iter())
                    .map(|name| columns.iter().position(|column| eq_names(column, name)))
                    .collect::<Option<SmallVec<[usize; 4]>>>()?;
                Some((index, order))
            })
    }

    /// The ids `tuple`, a `tuple_index`, holds for `key`, at most `max`,
    /// appended to `out`. None for a value not of its column's type or a
    /// FLOAT column, as the index's hash misses an equal value of another
    /// kind, and for a view whose removals the index history declines
    pub(super) fn tuple_equality_candidates(
        &self,
        (index, order): &TupleIndex,
        key: &[Value],
        max: usize,
        out: &mut Vec<i64>,
    ) -> Result<Option<crate::storage::traits::CappedEqual>> {
        use crate::storage::traits::CappedEqual;
        let ordered: SmallVec<[Value; 4]> = order.iter().map(|&at| key[at].clone()).collect();
        let types = index.data_types();
        let exact = (ordered.iter().zip(types)).all(|(value, &data_type)| {
            value.data_type() == data_type && data_type != DataType::Float
        });
        if !exact {
            return Ok(None);
        }
        let start = out.len();
        match index.get_row_ids_equal_capped_into(&ordered, max, out) {
            Some(CappedEqual::Copied) => {}
            other => return Ok(other),
        }
        if let Some(view) = self.view.as_ref() {
            let history = HistoryProbe::new(&self.version_store, view);
            history.add_to(&**index, &|stored| stored == &ordered[..], &mut |id| {
                out.push(id)
            });
            if history.declined() {
                out.truncate(start);
                return Ok(None);
            }
        }
        if out.len() - start > max {
            out.truncate(start);
            return Ok(Some(CappedEqual::OverCap));
        }
        Ok(Some(CappedEqual::Copied))
    }
}
