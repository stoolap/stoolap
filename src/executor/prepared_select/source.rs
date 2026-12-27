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

/// `rows` compiled by `compile`, value by value
pub(super) fn source_programs(
    rows: &[Vec<Expression>],
    compile: impl Fn(&Expression) -> Result<SharedProgram>,
) -> Result<SourcePrograms> {
    // A value written again shares its program, and a constant it folds
    let mut compiled: KeyMap<ExprKey, SharedProgram> = KeyMap::default();
    let mut program = |value: &Expression| match compiled.entry(ExprKey::exact(value)) {
        std::collections::hash_map::Entry::Occupied(held) => Ok(CompactArc::clone(held.get())),
        std::collections::hash_map::Entry::Vacant(slot) => {
            Ok(CompactArc::clone(slot.insert(compile(value)?)))
        }
    };
    rows.iter()
        .map(|row| row.iter().map(&mut program).collect())
        .collect()
}

/// Whether a source's rows of `columns` still have the columns `schema`
/// was prepared over, in its order
pub(super) fn source_fits(columns: &[String], schema: &Schema) -> bool {
    columns.len() == schema.columns.len()
        && columns
            .iter()
            .zip(&schema.columns)
            .all(|(c, s)| eq_names(c, &s.name))
}

/// The rows of a VALUES list, or the arguments of a table function as one
/// row, when a value in them holds a subquery
pub(super) fn source_values(table_expr: Option<&Expression>) -> Option<&[Vec<Expression>]> {
    let values = match table_expr? {
        Expression::ValuesSource(values) => values.rows.as_slice(),
        Expression::FunctionTableSource(function) => std::slice::from_ref(&function.arguments),
        _ => return None,
    };
    values
        .iter()
        .flatten()
        .any(has_subqueries)
        .then_some(values)
}

/// One source a join reads: the name qualifying its columns, lowercase,
/// None for a source without one, their names when known before the join
/// reads it, and how many there are when that is known
pub(crate) struct JoinLeaf {
    pub(crate) name: Option<String>,
    pub(crate) columns: Option<Vec<String>>,
    pub(crate) width: Option<usize>,
}

/// A derived table's columns as its scope's schema: their names and no
/// type, so a value compared with one is not read as a column's type
pub(super) fn untyped_schema(name: &str, columns: &[String]) -> Schema {
    let columns = columns
        .iter()
        .enumerate()
        .map(|(i, name)| SchemaColumn::new(i, name.as_str(), DataType::Null, true, false))
        .collect();
    Schema::new(name, columns)
}

/// The names `schema`'s rows are read under, the row id slot last when they
/// are `widened`
pub(crate) fn read_names(schema: &Schema, widened: bool) -> CompactArc<Vec<String>> {
    let names = schema.column_names_arc();
    match widened {
        true => CompactArc::new(names.iter().cloned().chain([ROWID_SLOT.into()]).collect()),
        false => names,
    }
}

/// `rows`, each with its row id past its columns when `widen`
pub(super) fn widened_rows(mut rows: RowVec, widen: bool) -> RowVec {
    if widen {
        for (id, row) in rows.iter_mut() {
            row.push(Value::Integer(*id));
        }
    }
    rows
}

/// `row` with its row id `id` past its columns, read under the row id slot
pub(crate) fn widened(mut row: Row, id: i64) -> Row {
    row.push(Value::Integer(id));
    row
}

/// Rows read in place of a scan: the ones a primary key equality read by
/// key, or a block source's, lent for one call
pub(super) struct PointRows<R> {
    pub(super) rows: R,
    pub(super) at: Option<usize>,
}

impl<R: std::ops::Deref<Target = Vec<(i64, Row)>> + Send> Scanner for PointRows<R> {
    fn next(&mut self) -> bool {
        let at = self.at.map_or(0, |at| at + 1);
        self.at = Some(at);
        at < self.rows.len()
    }

    fn row(&self) -> &Row {
        &self.rows[self.at.unwrap_or(0)].1
    }

    fn current_row_id(&self) -> i64 {
        self.rows[self.at.unwrap_or(0)].0
    }

    fn err(&self) -> Option<&Error> {
        None
    }

    fn close(&mut self) -> Result<()> {
        Ok(())
    }
}

/// A table's rows with each one's row id past its columns
pub(super) struct Widened {
    pub(super) scan: Box<dyn Scanner>,
    pub(super) row: Row,
}

impl Scanner for Widened {
    fn next(&mut self) -> bool {
        if !self.scan.next() {
            return false;
        }
        self.row = widened(self.scan.take_row(), self.scan.current_row_id());
        true
    }

    fn row(&self) -> &Row {
        &self.row
    }

    fn take_row(&mut self) -> Row {
        std::mem::take(&mut self.row)
    }

    fn current_row_id(&self) -> i64 {
        self.scan.current_row_id()
    }

    fn err(&self) -> Option<&Error> {
        self.scan.err()
    }

    fn close(&mut self) -> Result<()> {
        self.scan.close()
    }
}

/// The schema of a scope read before any row: a table without columns
pub(crate) static NO_COLUMNS: std::sync::LazyLock<Schema> =
    std::sync::LazyLock::new(|| Schema::new("", Vec::new()));

/// Each subquery's table or source rows by its id; None for a block without
/// FROM, or one run as a statement of its own
pub(super) type BlockInputs = SmallVec<[Option<BlockInput>; 2]>;

/// What a run's subqueries read, opened before the run reads a row
#[derive(Default)]
pub(super) struct BlockTables {
    pub(super) inputs: BlockInputs,
    /// The schema epoch before the first was opened: under a later one, a
    /// table opened may not have the columns its name has
    pub(super) schema_epoch: u64,
}

/// A block source's rows, shared by every outer row of a run
pub(super) type SourceRows = CompactArc<Vec<(i64, Row)>>;

/// What a block reads its candidates from
pub(super) enum BlockInput {
    Table(Box<dyn Table>),
    /// A view's, CTE's, VALUES list's, table function's or derived table's
    /// rows, read once per run
    Rows(SourceRows),
    /// The same, read when a call first needs them
    Lazy(std::cell::OnceCell<SourceRows>),
    /// A cut table function's arguments, evaluated on first use
    Function(Box<FunctionInput>),
}

#[derive(Default)]
pub(super) struct FunctionInput {
    pub(super) arguments: OnceCell<Result<Vec<Value>>>,
    /// The rows made so far for calls whose range reads no outer row, and
    /// the count the stream was opened with
    pub(super) made: OnceCell<(Option<usize>, Arc<parking_lot::Mutex<MadeRows>>)>,
}

/// A table function's rows its calls in one run have read so far, and the
/// stream past them; each row is made once, by the first call that reaches it
pub(super) struct MadeRows {
    pub(super) rows: Arc<Vec<(i64, Row)>>,
    /// None once the stream ended
    pub(super) rest: Option<FunctionRows>,
    pub(super) error: Option<Error>,
}

/// The rows held while a [`MadeScanner`] extends the shared ones in place
static NO_MADE_ROWS: std::sync::LazyLock<Arc<Vec<(i64, Row)>>> =
    std::sync::LazyLock::new(|| Arc::new(Vec::new()));

/// One call's read of [`MadeRows`]: the rows made, then the stream
pub(super) struct MadeScanner {
    made: Arc<parking_lot::Mutex<MadeRows>>,
    rows: Arc<Vec<(i64, Row)>>,
    at: Option<usize>,
    err: Option<Error>,
}

impl MadeScanner {
    pub(super) fn new(made: &Arc<parking_lot::Mutex<MadeRows>>) -> Self {
        Self {
            rows: Arc::clone(&made.lock().rows),
            made: Arc::clone(made),
            at: None,
            err: None,
        }
    }

    /// Whether row `at` is made: by another call already, or from the stream.
    /// Kept out of [`Scanner::next`], whose rows already made take no frame
    #[inline(never)]
    fn make(&mut self, at: usize) -> bool {
        // Without this call's handle the shared rows grow without a copy
        self.rows = Arc::clone(&NO_MADE_ROWS);
        let mut made = self.made.lock();
        let MadeRows { rows, rest, error } = &mut *made;
        if at >= rows.len()
            && let Some(stream) = rest
        {
            if QueryResult::next(stream) {
                let id = rows.len() as i64;
                Arc::make_mut(rows).push((id, QueryResult::take_row(stream)));
            } else {
                *error = stream.last_error();
                *rest = None;
            }
        }
        self.rows = Arc::clone(rows);
        if at < self.rows.len() {
            return true;
        }
        self.err = error.clone();
        false
    }
}

impl Scanner for MadeScanner {
    fn next(&mut self) -> bool {
        let at = self.at.map_or(0, |at| at + 1);
        self.at = Some(at);
        at < self.rows.len() || self.make(at)
    }

    fn row(&self) -> &Row {
        &self.rows[self.at.unwrap_or(0)].1
    }

    fn current_row_id(&self) -> i64 {
        self.rows[self.at.unwrap_or(0)].0
    }

    fn err(&self) -> Option<&Error> {
        self.err.as_ref()
    }

    fn close(&mut self) -> Result<()> {
        Ok(())
    }
}

impl BlockInput {
    pub(super) fn table(&self) -> Option<&dyn Table> {
        match self {
            Self::Table(table) => Some(&**table),
            Self::Rows(_) | Self::Lazy(_) | Self::Function(_) => None,
        }
    }

    pub(super) fn row_count(&self) -> usize {
        match self {
            Self::Table(table) => table.row_count_hint(),
            Self::Rows(rows) => rows.len(),
            Self::Lazy(rows) => rows.get().map_or(1, |rows| rows.len()),
            Self::Function(_) => 1,
        }
    }
}

/// The one row without columns a block without FROM reads
pub(super) struct OneRow {
    pub(super) row: Row,
    pub(super) read: bool,
}

impl Scanner for OneRow {
    fn next(&mut self) -> bool {
        !std::mem::replace(&mut self.read, true)
    }

    fn row(&self) -> &Row {
        &self.row
    }

    fn err(&self) -> Option<&Error> {
        None
    }

    fn close(&mut self) -> Result<()> {
        Ok(())
    }
}

/// A view's or a derived table's stream, read as a table's scan; a row's
/// id is its place in the stream, by which a sort's ties keep that order
pub(super) struct SourceScanner {
    result: Box<dyn QueryResult>,
    err: Option<Error>,
    read: i64,
}

impl SourceScanner {
    pub(super) fn new(result: Box<dyn QueryResult>) -> Self {
        Self {
            result,
            err: None,
            read: 0,
        }
    }
}

impl Scanner for SourceScanner {
    fn next(&mut self) -> bool {
        if self.result.next() {
            self.read += 1;
            return true;
        }
        self.err = self.result.last_error();
        false
    }

    fn current_row_id(&self) -> i64 {
        self.read
    }

    fn row(&self) -> &Row {
        self.result.row()
    }

    fn take_row(&mut self) -> Row {
        self.result.take_row()
    }

    fn err(&self) -> Option<&Error> {
        self.err.as_ref()
    }

    fn close(&mut self) -> Result<()> {
        self.result.close()
    }

    fn estimated_count(&self) -> Option<usize> {
        self.result.estimated_count()
    }
}
