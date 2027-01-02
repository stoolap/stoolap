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

use super::super::column::ColumnData;
use super::super::secondary::tests::SERIAL;
use super::super::side_index::SideIndexDef;
use super::super::writer::VolumeBuilder;
use super::top_k::{KeptRows, TopK};
use super::*;
use crate::core::{Operator, SchemaBuilder};
use std::path::{Path, PathBuf};

use super::super::manifest::SegmentMeta;

/// A top-k over `(key, row id)` offers, on column 0
fn top_k(k: usize, ascending: bool, offers: &[(i64, i64)]) -> TopK {
    let mut keep = TopK::new(k, 0, ascending, !ascending);
    for &(key, row_id) in offers {
        keep.offer(row_id, Row::from_values(vec![Value::Integer(key)]));
    }
    keep
}

/// The row ids `keep` gives past `offset`, every row of it built
fn built(keep: TopK, offset: usize) -> Vec<i64> {
    let rows = keep.into_rows(offset, |_, _, _| panic!("no sealed row is held"));
    rows.unwrap().into_iter().map(|(id, _)| id).collect()
}

#[test]
fn shown_positions_begin_and_end_inside_a_word() {
    // Positions 3, 63, 70, 71 and 130
    let bits = [1 << 3 | 1 << 63, 1 << 6 | 1 << 7, 1 << 2];
    let shown = |positions| ShownPositions::within(&bits, positions).collect::<Vec<_>>();
    assert_eq!(shown(0..192), [3, 63, 70, 71, 130]);
    assert_eq!(shown(4..71), [63, 70]);
    assert_eq!(shown(71..130), [71]);
    assert_eq!(shown(128..131), [130]);
    assert!(shown(131..192).is_empty());
    assert!(shown(192..192).is_empty());
}

/// Every list of one to three of `cells`
fn short_lists<T: Copy>(cells: &[T]) -> Vec<Vec<T>> {
    let mut lists: Vec<Vec<T>> = cells.iter().map(|&cell| vec![cell]).collect();
    let mut from = 0;
    for _ in 0..2 {
        let until = lists.len();
        for at in from..until {
            for &cell in cells {
                let mut longer = lists[at].clone();
                longer.push(cell);
                lists.push(longer);
            }
        }
        from = until;
    }
    lists
}

/// Holds the zone map of every short column of `cells` against the rows'
/// own rule: it proves a condition exactly when no cell is NULL or NaN and
/// each passes, and never one that pruning rules out
fn check_proof<T: Copy + PartialEq + std::fmt::Debug>(
    cells: &[Option<T>],
    is_nan: impl Fn(T) -> bool,
    column: impl Fn(&[Option<T>]) -> ColumnData,
    probe: impl Fn(T) -> Value,
    passes: impl Fn(T, T, Operator) -> bool,
) {
    use Operator::{Eq, Gt, Gte, Like, Lt, Lte, Ne};
    let (mut proved, mut refused) = (0, 0);
    for list in short_lists(cells) {
        let zone = column(&list).zone_map_for_range(0, list.len());
        let nans = list.iter().flatten().any(|&cell| is_nan(cell));
        for target in cells.iter().flatten().copied() {
            let value = probe(target);
            for op in [Eq, Ne, Gt, Gte, Lt, Lte, Like] {
                let named = !matches!(op, Ne | Like);
                let each = (list.iter()).all(|cell| cell.is_some_and(|c| passes(c, target, op)));
                let proof = zone.all_pass(op, &value, nans);
                assert_eq!(proof, named && !nans && each, "{list:?} {op:?} {target:?}");
                let may = match op {
                    Eq => zone.may_contain_eq(&value, nans),
                    Gt | Gte => zone.may_contain_gte(&value, nans),
                    Lt | Lte => zone.may_contain_lte(&value, nans),
                    _ => true,
                };
                assert!(may || !proof, "pruned: {list:?} {op:?} {target:?}");
                proved += usize::from(proof);
                refused += usize::from(!proof);
            }
        }
    }
    assert!(proved > 100 && refused > 100, "{proved} {refused}");
}

#[test]
fn a_zone_proves_a_condition_exactly_when_each_of_its_rows_passes() {
    let nulls = |list: &[Option<i64>]| list.iter().map(Option::is_none).collect::<Vec<_>>();
    let words = |list: &[Option<i64>]| list.iter().map(|c| c.unwrap_or(0)).collect::<Vec<_>>();
    check_proof(
        &[
            None,
            Some(i64::MIN),
            Some(-1),
            Some(0),
            Some(1),
            Some(i64::MAX),
        ],
        |_| false,
        |list| ColumnData::Int64 {
            values: words(list),
            nulls: nulls(list),
        },
        Value::Integer,
        compare_i64,
    );
    // Stored times: nanoseconds between 1680 and 2254, microseconds outside
    let (from, until) = (-9_151_488_000_000_000_000, 8_962_185_600_000_000_000);
    check_proof(
        &[
            None,
            Some(from - 5),
            Some(from),
            Some(0),
            Some(until - 1),
            Some(until + 5),
        ],
        |_| false,
        |list| ColumnData::TimestampWords {
            values: words(list),
            nulls: nulls(list),
        },
        super::super::writer::timestamp_value,
        compare_i64,
    );
    let floats = [
        f64::NEG_INFINITY,
        -1.0,
        -0.0,
        0.0,
        1.0,
        f64::INFINITY,
        f64::NAN,
    ];
    let cells: Vec<Option<f64>> = floats.into_iter().map(Some).chain([None]).collect();
    check_proof(
        &cells,
        f64::is_nan,
        |list| ColumnData::Float64 {
            values: list.iter().map(|c| c.unwrap_or(0.0)).collect(),
            nulls: list.iter().map(Option::is_none).collect(),
        },
        Value::Float,
        compare_f64,
    );
}

#[test]
fn bounds_prove_nothing_of_another_type_a_zero_in_a_v4_file_or_a_time_in_the_older_form() {
    let integers = ColumnData::Int64 {
        values: vec![1, 2],
        nulls: vec![false, false],
    };
    let zone = integers.zone_map_for_range(0, 2);
    assert!(zone.all_pass(Operator::Lte, &Value::Integer(5), false));
    assert!(!zone.all_pass(Operator::Lte, &Value::Float(5.0), false));

    let schema = SchemaBuilder::new("t")
        .column("id", DataType::Integer, false, true)
        .column("ts", DataType::Timestamp, true, false)
        .build();
    let time = |text| Value::Timestamp(crate::core::parse_timestamp(text).unwrap());
    let mut builder = VolumeBuilder::with_capacity(&schema, 1);
    let row = vec![Value::Integer(0), time("2024-01-01 00:00:00")];
    builder.add_row(0, &Row::from_values(row));
    let vol = builder.finish().unwrap();
    let dir = tempfile::tempdir().unwrap();
    let older = super::super::io::write_volume_to_disk_v4(dir.path(), "t", 1, &vol).unwrap();
    let older = super::super::io::read_volume_from_disk(&older).unwrap();
    let later = time("2025-01-01 00:00:00");
    assert!(vol.meta.all_pass(1, Operator::Lte, &later));
    assert!(!older.meta.all_pass(1, Operator::Lte, &later));
    assert!(!older.meta.all_pass(0, Operator::Gte, &Value::Integer(0)));
    // A V5 file may hold times in the older form too: its other columns prove
    let mut marked = (*vol.meta).clone();
    marked.legacy_timestamps = vec![1];
    assert!(!marked.all_pass(1, Operator::Lte, &later));
    assert!(marked.all_pass(0, Operator::Gte, &Value::Integer(0)));
}

#[test]
fn kept_rows_let_a_volume_go_when_the_next_one_begins() {
    use super::super::writer::{ColSource, ColumnMapping};
    let schema = test_schema();
    let volume = |ids: [i64; 2]| {
        let mut builder = VolumeBuilder::with_capacity(&schema, 2);
        for id in ids {
            let row = Row::from_values(vec![Value::Integer(id), Value::Float(id as f64)]);
            builder.add_row(id, &row);
        }
        Arc::new(builder.finish().unwrap())
    };
    let identity = ColumnMapping {
        sources: vec![ColSource::Volume(0), ColSource::Volume(1)],
        names: Vec::new(),
        is_identity: true,
    };
    let volumes = vec![
        (volume([1, 2]), identity.clone()),
        (volume([10, 11]), identity),
    ];
    let mut kept = KeptRows {
        volumes: &volumes,
        known: &[true, false],
        reader: None,
    };
    let mut row = Row::from_values(vec![Value::Integer(2), Value::Null(DataType::Float)]);
    kept.fill(0, 1, &mut row).unwrap();
    assert_eq!(row.get(1), Some(&Value::Float(2.0)));
    assert_eq!(Arc::strong_count(&volumes[0].0), 2, "the reader holds it");
    let mut row = Row::from_values(vec![Value::Integer(10), Value::Null(DataType::Float)]);
    kept.fill(1, 0, &mut row).unwrap();
    assert_eq!(row.get(1), Some(&Value::Float(10.0)));
    assert_eq!(
        Arc::strong_count(&volumes[0].0),
        1,
        "the first volume's reader went with its groups"
    );
}

/// The offers' row ids as the full sort orders them: key, then the
/// oldest row id, in either order
fn best_first(ascending: bool, offers: &[(i64, i64)]) -> Vec<(i64, i64)> {
    let mut sorted = offers.to_vec();
    sorted.sort_unstable_by(|a, b| match ascending {
        true => a.0.cmp(&b.0).then(a.1.cmp(&b.1)),
        false => b.0.cmp(&a.0).then(a.1.cmp(&b.1)),
    });
    sorted
}

#[test]
fn a_top_k_fed_best_first_builds_no_heap() {
    for ascending in [true, false] {
        let offers: Vec<(i64, i64)> = (0..20).map(|i| (i / 3, i)).collect();
        let offers = best_first(ascending, &offers);
        let keep = top_k(5, ascending, &offers);
        assert!(keep.heap.is_empty(), "ascending {ascending}");
        let want: Vec<i64> = offers[..5].iter().map(|&(_, id)| id).collect();
        let got: Vec<i64> = built(keep, 0);
        assert_eq!(got, want, "ascending {ascending}");
    }
}

#[test]
fn a_better_row_after_k_builds_the_heap_once_and_replaces_the_worst() {
    let mut keep = top_k(3, true, &[(10, 1), (20, 2), (30, 3), (40, 4)]);
    assert!(keep.heap.is_empty());
    assert_eq!(keep.worst_key(), Some(&Value::Integer(30)));
    keep.offer(5, Row::from_values(vec![Value::Integer(15)]));
    assert_eq!(keep.heap.len(), 3);
    assert!(keep.filling.is_empty());
    assert_eq!(keep.worst_key(), Some(&Value::Integer(20)));
    let got: Vec<i64> = built(keep, 0);
    assert_eq!(got, [1, 5, 2]);
}

#[test]
fn a_top_k_answers_as_the_full_sort_whatever_the_arrival_order() {
    let mut seed = 11u64;
    for case in 0..400 {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let n = (seed >> 58) as usize;
        let k = 1 + (seed >> 40) as usize % 12;
        let ascending = seed & 1 == 0;
        // Few distinct keys, so equal keys tie on the row id
        let offers: Vec<(i64, i64)> = (0..n)
            .map(|i| {
                let mix = seed.rotate_left(i as u32 * 7) ^ (i as u64).wrapping_mul(0x9e37);
                ((mix % 5) as i64, i as i64)
            })
            .collect();
        let mut keep = TopK::new(k, 0, ascending, !ascending);
        for (seen, &(key, row_id)) in offers.iter().enumerate() {
            keep.offer(row_id, Row::from_values(vec![Value::Integer(key)]));
            let held = best_first(ascending, &offers[..=seen]);
            let worst = (held.len() >= k).then(|| Value::Integer(held[k - 1].0));
            assert_eq!(keep.worst_key(), worst.as_ref(), "case {case} after {seen}");
            for bound in -1..6 {
                let bound = Value::Integer(bound);
                let want = worst.as_ref().is_some_and(|worst| {
                    let order = bound.cmp(worst);
                    if ascending {
                        order == std::cmp::Ordering::Greater
                    } else {
                        order == std::cmp::Ordering::Less
                    }
                });
                assert_eq!(keep.cannot_improve(&bound), want, "case {case}");
            }
        }
        let offset = (seed >> 20) as usize % (k + 1);
        let want: Vec<i64> = best_first(ascending, &offers)
            .into_iter()
            .take(k)
            .skip(offset)
            .map(|(_, id)| id)
            .collect();
        let got: Vec<i64> = built(keep, offset);
        assert_eq!(got, want, "case {case}: k {k}, ascending {ascending}");
    }
}

/// Helper: create a SegmentManager with one segment from given rows.
fn make_segment_mgr(schema: &Schema, rows: &[(i64, Row)]) -> Arc<SegmentManager> {
    let mut builder = VolumeBuilder::with_capacity(schema, rows.len());
    for (id, row) in rows {
        builder.add_row(*id, row);
    }
    let vol = Arc::new(builder.finish().unwrap());
    let min_id = rows.first().map(|(id, _)| *id).unwrap_or(0);
    let max_id = rows.last().map(|(id, _)| *id).unwrap_or(0);

    let mgr = Arc::new(SegmentManager::new("test", None));
    mgr.register_segment(
        1,
        vol,
        SegmentMeta {
            segment_id: 1,
            file_path: PathBuf::from("test.vol"),
            row_count: rows.len(),
            min_row_id: min_id,
            max_row_id: max_id,
            schema_version: 0,
            creation_lsn: 0,
            seal_seq: 0,
        },
        None,
    )
    .unwrap();
    mgr
}

#[test]
fn a_sealed_select_shares_columns_and_can_transfer_its_rows() {
    let schema = test_schema();
    let row = Row::from_values(vec![Value::Integer(1), Value::Float(10.0)]);
    let mgr = make_segment_mgr(&schema, &[(1, row.clone())]);
    let table = SegmentedTable::new(Box::new(MockHotTable::new(schema, vec![])), mgr);

    let mut result = Table::select(&table, &["id", "value"], None).unwrap();
    let columns = result.columns_arc().unwrap();
    assert_eq!(columns.as_slice(), &["id", "value"]);
    assert!(crate::common::CompactArc::ptr_eq(
        &columns,
        &result.columns_arc().unwrap()
    ));
    assert_eq!(result.exact_len(), Some(1));
    let rows = result.try_into_arc_rows().unwrap();
    assert_eq!(rows.as_slice(), &[row]);
    assert!(!result.next());
}

/// Minimal test table for the hot buffer
struct MockHotTable {
    schema: Schema,
    rows: Vec<(i64, Row)>,
    side: Option<SideIndexDef>,
    /// Ids with a hot version no reader sees
    unseen: Vec<i64>,
    hint: usize,
}

impl MockHotTable {
    fn new(schema: Schema, rows: Vec<(i64, Row)>) -> Self {
        Self {
            schema,
            rows,
            side: None,
            unseen: Vec::new(),
            hint: usize::MAX,
        }
    }
}

impl Table for MockHotTable {
    fn name(&self) -> &str {
        "test"
    }
    // Quiet at one epoch: the commit that left `unseen` published
    // before any read of the mock
    fn publish_epoch_if_quiet(&self) -> Option<u64> {
        Some(0)
    }
    fn validate_row(&self, _: &mut Row) -> Result<()> {
        Ok(())
    }
    fn plan_update(
        &mut self,
        _: ScanAccess<'_>,
        _: Option<&dyn Expression>,
        _: &mut RowSetter<'_>,
        _: Option<&KeyMap<i64, u64>>,
        _: &mut PlannedUpdate,
        _: Deadline,
    ) -> Result<()> {
        Ok(())
    }
    fn has_row_id(&self, row_id: i64) -> Result<bool> {
        Ok(self.unseen.contains(&row_id))
    }
    fn schema(&self) -> &Schema {
        &self.schema
    }
    fn for_each_side_index_def(&self, each: &mut dyn FnMut(SideIndexDef)) {
        if let Some(def) = &self.side {
            each(def.clone());
        }
    }
    fn for_each_unique_non_pk_index(
        &self,
        _: &mut dyn FnMut(&dyn Index) -> Result<()>,
    ) -> Result<()> {
        Ok(())
    }
    fn txn_id(&self) -> i64 {
        1
    }
    fn layout_token(&self) -> LayoutToken {
        unreachable!("the mock hot table is read directly")
    }
    fn schema_arc(&self) -> CompactArc<Schema> {
        unreachable!("the mock hot table is read directly")
    }
    fn create_column(&mut self, _: &str, _: DataType, _: bool) -> Result<()> {
        Ok(())
    }
    fn drop_column(&mut self, _: &str) -> Result<()> {
        Ok(())
    }
    fn insert_with_id(&mut self, row: Row) -> Result<(i64, Row)> {
        let id = self.rows.len() as i64 + 1000;
        self.rows.push((id, row.clone()));
        Ok((id, row))
    }
    fn insert_batch(&mut self, rows: Vec<Row>) -> Result<()> {
        for row in rows {
            self.insert(row)?;
        }
        Ok(())
    }
    fn update(
        &mut self,
        _: ScanAccess<'_>,
        _: Option<&dyn Expression>,
        _: &mut dyn FnMut(i64, Row) -> Result<(Row, bool)>,
        _: Deadline,
    ) -> Result<i32> {
        Ok(0)
    }
    fn update_by_row_ids(
        &mut self,
        _: &[i64],
        _: &mut dyn FnMut(i64, Row) -> Result<(Row, bool)>,
    ) -> Result<i32> {
        Ok(0)
    }
    fn delete_by_row_ids(&mut self, _: &[i64]) -> Result<i32> {
        Ok(0)
    }
    fn delete_found(
        &mut self,
        _: &mut Vec<i64>,
        _: &FoundVersions,
        _: &mut Vec<(i64, Row, VersionMark)>,
        _: Deadline,
    ) -> Result<i32> {
        Ok(0)
    }
    fn get_active_row_ids(&self, _: Deadline) -> Result<Vec<i64>> {
        Ok(self.rows.iter().map(|(id, _)| *id).collect())
    }
    fn collect_hot_row_ids_into(&self, dest: &mut crate::common::KeySet<i64>) {
        for (id, _) in &self.rows {
            dest.insert(*id);
        }
        dest.extend(self.unseen.iter().copied());
    }
    fn row_count_hint(&self) -> usize {
        self.hint
    }
    fn has_visible_row(&self, row_id: i64, _: Deadline) -> Result<bool> {
        Ok(self.rows.iter().any(|(id, _)| *id == row_id))
    }
    fn delete(
        &mut self,
        _: ScanAccess<'_>,
        _: Option<&dyn Expression>,
        _: Deadline,
    ) -> Result<i32> {
        Ok(0)
    }
    fn scan(
        &self,
        _: &[usize],
        _: Option<&dyn Expression>,
        _: Deadline,
    ) -> Result<Box<dyn Scanner>> {
        Ok(Box::new(crate::storage::mvcc::MVCCScanner::from_rows(
            self.rows.iter().cloned().collect(),
            CompactArc::new(self.schema.clone()),
            Vec::new(),
        )))
    }
    fn collect_all_rows(&self, _: Option<&dyn Expression>) -> Result<RowVec> {
        let mut rv = RowVec::with_capacity(self.rows.len());
        for (id, row) in &self.rows {
            rv.push((*id, row.clone()));
        }
        Ok(rv)
    }
    fn close(&mut self) -> Result<()> {
        Ok(())
    }
    fn commit(&mut self) -> Result<()> {
        Ok(())
    }
    fn rollback(&mut self) {}
    fn rollback_to_timestamp_with_pending(&self, _: i64, _: &[i64]) {}
    fn has_local_changes(&self) -> bool {
        false
    }
    fn create_index(&self, _: &str, _: &[&str], _: bool) -> Result<()> {
        Ok(())
    }
    fn drop_index(&self, _: &str) -> Result<()> {
        Ok(())
    }
    fn create_btree_index(&self, _: &str, _: bool, _: Option<&str>) -> Result<()> {
        Ok(())
    }
    fn rename_column(&mut self, _: &str, _: &str) -> Result<()> {
        Ok(())
    }
    fn select(&self, _: &[&str], _: Option<&dyn Expression>) -> Result<Box<dyn QueryResult>> {
        Err(crate::core::Error::internal("not implemented"))
    }
    fn row_count(&self, _: Deadline) -> Result<usize> {
        Ok(self.rows.len())
    }
    fn fast_row_count(&self) -> Result<Option<usize>> {
        Ok(Some(self.rows.len()))
    }
    fn max_column(&self, col_idx: usize, _: Deadline) -> Result<Option<Option<Value>>> {
        let mut max: Option<Value> = None;
        for (_, row) in &self.rows {
            if let Some(val) = row.get(col_idx)
                && !val.is_null()
            {
                match &max {
                    None => max = Some(val.clone()),
                    Some(current) => {
                        if let Ok(std::cmp::Ordering::Greater) = val.compare(current) {
                            max = Some(val.clone());
                        }
                    }
                }
            }
        }
        Ok(Some(max))
    }
    fn sum_column(&self, col_idx: usize, _: Deadline) -> Result<Option<SumAccumulator>> {
        let mut sum = SumAccumulator::default();
        for (_, row) in &self.rows {
            if let Some(value) = row.get(col_idx) {
                sum.add(value);
            }
        }
        Ok(Some(sum))
    }
}

fn test_schema() -> Schema {
    SchemaBuilder::new("test")
        .column("id", DataType::Integer, false, true)
        .column("value", DataType::Float, false, false)
        .build()
}

#[test]
fn test_hot_only() {
    let schema = test_schema();
    let hot = MockHotTable::new(
        schema.clone(),
        vec![
            (
                1,
                Row::from_values(vec![Value::Integer(1), Value::Float(10.0)]),
            ),
            (
                2,
                Row::from_values(vec![Value::Integer(2), Value::Float(20.0)]),
            ),
        ],
    );
    let table = SegmentedTable::hot_only(Box::new(hot));

    assert_eq!(table.row_count(Deadline::NONE).unwrap(), 2);
    assert_eq!(table.segment_count(), 0);
}

/// A hot table that makes indexes by `create_index` alone makes them
/// as before with no sealed rows, and is refused a unique one over
/// sealed rows it cannot judge its own rows against
#[test]
fn a_hot_table_with_no_judged_build_makes_its_indexes_as_before() {
    let schema = test_schema();
    let table = SegmentedTable::hot_only(Box::new(MockHotTable::new(schema.clone(), vec![])));
    table.create_index("ix", &["value"], true).unwrap();
    table.create_btree_index("value", true, None).unwrap();
    let sealed = vec![(
        1,
        Row::from_values(vec![Value::Integer(1), Value::Float(10.0)]),
    )];
    let mgr = make_segment_mgr(&schema, &sealed);
    let table = SegmentedTable::new(Box::new(MockHotTable::new(schema, vec![])), mgr);
    table.create_index("ix", &["value"], false).unwrap();
    for made in [
        table.create_index("ux", &["value"], true),
        table.create_btree_index("value", true, None),
    ] {
        assert!(
            matches!(made, Err(crate::core::Error::NotSupported(_))),
            "{made:?}"
        );
    }
}

#[test]
fn test_row_count_merges() {
    let schema = test_schema();

    let hot = MockHotTable::new(
        schema.clone(),
        vec![
            (
                100,
                Row::from_values(vec![Value::Integer(100), Value::Float(500.0)]),
            ),
            (
                101,
                Row::from_values(vec![Value::Integer(101), Value::Float(600.0)]),
            ),
        ],
    );

    let seg_rows: Vec<(i64, Row)> = vec![
        (
            1,
            Row::from_values(vec![Value::Integer(1), Value::Float(10.0)]),
        ),
        (
            2,
            Row::from_values(vec![Value::Integer(2), Value::Float(20.0)]),
        ),
        (
            3,
            Row::from_values(vec![Value::Integer(3), Value::Float(30.0)]),
        ),
    ];
    let mgr = make_segment_mgr(&schema, &seg_rows);

    let table = SegmentedTable::new(Box::new(hot), mgr);

    assert_eq!(table.row_count(Deadline::NONE).unwrap(), 5); // 3 segment + 2 hot
    assert_eq!(table.fast_row_count().unwrap(), Some(5));
}

#[test]
fn test_collect_all_rows_merges() {
    let schema = test_schema();

    let hot = MockHotTable::new(
        schema.clone(),
        vec![(
            100,
            Row::from_values(vec![Value::Integer(100), Value::Float(500.0)]),
        )],
    );

    let seg_rows: Vec<(i64, Row)> = vec![
        (
            1,
            Row::from_values(vec![Value::Integer(1), Value::Float(10.0)]),
        ),
        (
            2,
            Row::from_values(vec![Value::Integer(2), Value::Float(20.0)]),
        ),
    ];
    let mgr = make_segment_mgr(&schema, &seg_rows);

    let table = SegmentedTable::new(Box::new(hot), mgr);

    let rows = table.collect_all_rows(None).unwrap();
    assert_eq!(rows.len(), 3); // 2 segment + 1 hot
}

#[test]
fn test_max_column_merges() {
    let schema = test_schema();

    let hot = MockHotTable::new(
        schema.clone(),
        vec![(
            100,
            Row::from_values(vec![Value::Integer(100), Value::Float(500.0)]),
        )],
    );

    let seg_rows: Vec<(i64, Row)> = vec![
        (
            1,
            Row::from_values(vec![Value::Integer(1), Value::Float(10.0)]),
        ),
        (
            2,
            Row::from_values(vec![Value::Integer(2), Value::Float(30.0)]),
        ),
    ];
    let mgr = make_segment_mgr(&schema, &seg_rows);

    let table = SegmentedTable::new(Box::new(hot), mgr);

    let max = table.max_column(1, Deadline::NONE).unwrap();
    assert_eq!(max, Some(Some(Value::Float(500.0))));
}

#[test]
fn test_sum_column_merges() {
    let schema = test_schema();

    let hot = MockHotTable::new(
        schema.clone(),
        vec![(
            100,
            Row::from_values(vec![Value::Integer(100), Value::Float(500.0)]),
        )],
    );

    let seg_rows: Vec<(i64, Row)> = vec![
        (
            1,
            Row::from_values(vec![Value::Integer(1), Value::Float(10.0)]),
        ),
        (
            2,
            Row::from_values(vec![Value::Integer(2), Value::Float(20.0)]),
        ),
    ];
    let mgr = make_segment_mgr(&schema, &seg_rows);

    let table = SegmentedTable::new(Box::new(hot), mgr);

    let sum = table.sum_column(1, Deadline::NONE).unwrap().unwrap();
    assert_eq!(sum.sum().unwrap(), Value::Float(530.0));
    assert_eq!(sum.count(), 3);
}

#[test]
fn test_scan_merges_via_merging_scanner() {
    let schema = test_schema();

    let hot = MockHotTable::new(
        schema.clone(),
        vec![(
            100,
            Row::from_values(vec![Value::Integer(100), Value::Float(500.0)]),
        )],
    );

    let seg_rows: Vec<(i64, Row)> = vec![
        (
            1,
            Row::from_values(vec![Value::Integer(1), Value::Float(10.0)]),
        ),
        (
            2,
            Row::from_values(vec![Value::Integer(2), Value::Float(20.0)]),
        ),
    ];
    let mgr = make_segment_mgr(&schema, &seg_rows);

    let table = SegmentedTable::new(Box::new(hot), mgr);

    let all_col_indices: Vec<usize> = (0..schema.columns.len()).collect();
    let mut scanner = table.scan(&all_col_indices, None, Deadline::NONE).unwrap();

    let mut count = 0;
    let mut ids = Vec::new();
    while scanner.next() {
        if let Some(Value::Integer(id)) = scanner.row().get(0) {
            ids.push(*id);
        }
        count += 1;
    }
    assert_eq!(count, 3);
    assert_eq!(ids, vec![1, 2, 100]);
}

#[test]
fn test_insert_goes_to_hot_buffer() {
    let schema = test_schema();
    let hot = MockHotTable::new(schema.clone(), vec![]);

    let mut table = SegmentedTable::hot_only(Box::new(hot));
    assert_eq!(table.row_count(Deadline::NONE).unwrap(), 0);

    table
        .insert(Row::from_values(vec![
            Value::Integer(1),
            Value::Float(10.0),
        ]))
        .unwrap();
    assert_eq!(table.row_count(Deadline::NONE).unwrap(), 1);
}

#[test]
fn a_hot_table_without_its_own_checked_insert_judges_sealed_keys() {
    let schema = test_schema();
    let hot = MockHotTable::new(schema.clone(), vec![]);
    let sealed = vec![(
        2,
        Row::from_values(vec![Value::Integer(2), Value::Float(20.0)]),
    )];
    let mgr = make_segment_mgr(&schema, &sealed);
    let mut table = SegmentedTable::new(Box::new(hot), mgr);

    let repeated = table.insert(Row::from_values(vec![Value::Integer(2), Value::Float(1.0)]));
    assert!(
        matches!(
            repeated,
            Err(crate::core::Error::PrimaryKeyConstraint { row_id: 2 })
        ),
        "{repeated:?}"
    );
    table
        .insert(Row::from_values(vec![Value::Integer(3), Value::Float(1.0)]))
        .unwrap();
    assert_eq!(table.row_count(Deadline::NONE).unwrap(), 2);
}

#[test]
fn test_delete_tombstones_cold_row() {
    let schema = test_schema();
    let hot = MockHotTable::new(schema.clone(), vec![]);

    let seg_rows: Vec<(i64, Row)> = vec![
        (
            1,
            Row::from_values(vec![Value::Integer(1), Value::Float(10.0)]),
        ),
        (
            2,
            Row::from_values(vec![Value::Integer(2), Value::Float(20.0)]),
        ),
        (
            3,
            Row::from_values(vec![Value::Integer(3), Value::Float(30.0)]),
        ),
    ];
    let mgr = make_segment_mgr(&schema, &seg_rows);

    let mut table = SegmentedTable::new(Box::new(hot), Arc::clone(&mgr));

    // Delete row 2 via delete_by_row_ids
    let deleted = table.delete_by_row_ids(&[2]).unwrap();
    assert_eq!(deleted, 1);

    // Tombstones are deferred until commit. Before commit, the shared
    // segment manager still sees the row as live.
    assert_eq!(mgr.total_row_count(), 3);
    assert!(!mgr.is_tombstoned(2));

    // Published as a transaction's commit publishes them
    mgr.commit_pending_tombstones(table.txn_id(), 0);
    assert_eq!(mgr.total_row_count(), 2);
    assert!(mgr.is_tombstoned(2));
    assert!(mgr.row_exists(1).unwrap());
    assert!(mgr.row_exists(3).unwrap());
    assert!(!mgr.row_exists(2).unwrap());
}

/// A hot store that cannot gather the ids a snapshot sees leaves each
/// sealed row asked by `has_visible_row`, even where a walk would
/// gather: a hot version the snapshot does not see keeps the sealed
/// row a candidate, and the claim refuses it as a write conflict
#[test]
fn a_snapshot_write_over_a_hot_store_without_seen_ids_asks_each_row() {
    use crate::core::Operator;
    use crate::storage::expression::ComparisonExpr;
    let schema = test_schema();
    let seg_rows: Vec<(i64, Row)> = (1..=3)
        .map(|id| {
            let row = vec![Value::Integer(id), Value::Float(id as f64 * 10.0)];
            (id, Row::from_values(row))
        })
        .collect();
    let mgr = make_segment_mgr(&schema, &seg_rows);
    let mut hot = MockHotTable::new(schema.clone(), vec![]);
    hot.unseen = vec![2];
    hot.hint = 1;
    let mut table =
        SegmentedTable::with_snapshot(Box::new(hot), Arc::clone(&mgr), CommitCut::every());
    let mut filter = ComparisonExpr::new("value", Operator::Eq, Value::Float(20.0));
    filter.prepare_for_schema(table.schema());
    let conflict = |result: Result<i32>| {
        matches!(
            result,
            Err(crate::core::Error::WriteConflict {
                row_id: Some(2),
                ..
            })
        )
    };
    let mut setter = |id: i64, _: Row| {
        let row = vec![Value::Integer(id), Value::Float(99.0)];
        Ok((Row::from_values(row), true))
    };
    let updated = table.update(ScanAccess::Seq, Some(&filter), &mut setter, Deadline::NONE);
    assert!(conflict(updated.clone()), "update: {updated:?}");
    // The hot store quiet at the same epoch all along says nothing of
    // what the snapshot sees: the claim still asks the row
    let deleted = table.delete(ScanAccess::Seq, Some(&filter), Deadline::NONE);
    assert!(conflict(deleted.clone()), "delete: {deleted:?}");
    assert!(!mgr.is_pending_tombstone(table.pending(), 2));
    assert!(mgr.row_exists(2).unwrap());
    assert!(!mgr.is_tombstoned(2));
    assert!(matches!(
        table.hot_decides(3, Deadline::NONE).unwrap(),
        HotDecides::ByRow(_)
    ));
}

/// A volume whose producer ordered the rows itself is looked up by row
/// id all the same
#[test]
fn cold_rows_added_in_any_order_are_found_by_id() {
    let schema = test_schema();
    let mut builder = VolumeBuilder::with_capacity(&schema, 3);
    builder.allow_any_row_order();
    for (id, v) in [(3, 30.0), (1, 10.0), (2, 20.0)] {
        builder.add_row(
            id,
            &Row::from_values(vec![Value::Integer(id), Value::Float(v)]),
        );
    }
    let vol = Arc::new(builder.finish().unwrap());
    let mgr = Arc::new(SegmentManager::new("test", None));
    mgr.register_segment(
        1,
        vol,
        SegmentMeta {
            segment_id: 1,
            file_path: PathBuf::from("test.vol"),
            row_count: 3,
            min_row_id: 1,
            max_row_id: 3,
            schema_version: 0,
            creation_lsn: 0,
            seal_seq: 0,
        },
        None,
    )
    .unwrap();
    let hot = MockHotTable::new(schema.clone(), vec![]);
    let mut table = SegmentedTable::new(Box::new(hot), Arc::clone(&mgr));

    for id in 1..=3 {
        assert!(mgr.row_exists(id).unwrap(), "row {id} not found");
        let found = table.find_segment_row(id, Deadline::NONE).unwrap().unwrap();
        let row = found.volume.get_row(found.idx).unwrap();
        assert_eq!(
            row.get(0),
            Some(&Value::Integer(id)),
            "row {id} carries {row:?}"
        );
    }
    assert!(!mgr.row_exists(4).unwrap());

    // An ordered scan of the primary key walks the volume in id order,
    // not in the order the rows were added
    let first = |ascending: bool| -> Vec<i64> {
        table
            .collect_rows_ordered_by_index("id", ascending, !ascending, 3, 0, None, Deadline::NONE)
            .unwrap()
            .expect("the merge path answers a primary key order")
            .iter()
            .map(|(id, _)| *id)
            .collect()
    };
    assert_eq!(first(true), vec![1, 2, 3]);
    assert_eq!(first(false), vec![3, 2, 1]);

    assert_eq!(table.delete_by_row_ids(&[2]).unwrap(), 1);
    mgr.commit_pending_tombstones(table.txn_id(), 0);
    assert!(!mgr.row_exists(2).unwrap());
    assert!(mgr.row_exists(1).unwrap());
    assert!(mgr.row_exists(3).unwrap());
}

/// The first row of a key past a time is the one of smallest id wherever
/// the rows stand: volumes whose ids overlap or are in no order, rows
/// tombstoned, and rows still hot
#[test]
fn the_first_row_past_a_time_is_found_in_volumes_of_any_layout() {
    let schema = SchemaBuilder::new("h")
        .column("id", DataType::Integer, false, false)
        .column("ended", DataType::Timestamp, false, false)
        .column("began", DataType::Timestamp, false, false)
        .build();
    let time = chrono::DateTime::from_timestamp_nanos;
    let mut seed = 7u64;
    let mut next = |below: u64| {
        seed = (seed.wrapping_mul(6364136223846793005)).wrapping_add(1442695040888963407);
        (seed >> 33) % below
    };
    for case in 0..60 {
        // Each id in one of three volumes or hot, four keys among them
        let rows: Vec<(i64, i64, u64)> = (1..=40).map(|id| (id, next(4) as i64, next(4))).collect();
        let row = |id: i64, key: i64| {
            let (ended, began) = (time(id * 10), time(id * 10 - 45));
            Row::from_values(vec![
                Value::Integer(key),
                Value::Timestamp(ended),
                Value::Timestamp(began),
            ])
        };
        let mgr = Arc::new(SegmentManager::new("h", None));
        for place in 0..3 {
            let mut held: Vec<_> = rows.iter().filter(|(.., at)| *at == place).collect();
            if held.is_empty() {
                continue;
            }
            let bounds = (held[0].0, held[held.len() - 1].0);
            let mut builder = VolumeBuilder::with_capacity(&schema, held.len());
            if next(2) == 0 {
                builder.allow_any_row_order();
                held.sort_by_key(|(id, ..)| (id * 7) % 41);
            }
            for (id, key, _) in &held {
                builder.add_row(*id, &row(*id, *key));
            }
            let meta = SegmentMeta {
                segment_id: place + 1,
                file_path: PathBuf::from("h.vol"),
                row_count: held.len(),
                min_row_id: bounds.0,
                max_row_id: bounds.1,
                schema_version: 0,
                creation_lsn: 0,
                seal_seq: 0,
            };
            let volume = Arc::new(builder.finish().unwrap());
            mgr.register_segment(place + 1, volume, meta, None).unwrap();
        }
        let hot = (rows.iter().filter(|(.., at)| *at == 3))
            .map(|(id, key, _)| (*id, row(*id, *key)))
            .collect();
        let hot = MockHotTable::new(schema.clone(), hot);
        let mut table = SegmentedTable::new(Box::new(hot), Arc::clone(&mgr));
        let gone: Vec<i64> = (rows.iter())
            .filter(|(id, _, at)| *at < 3 && id % 5 == 0)
            .map(|(id, ..)| *id)
            .collect();
        table.delete_by_row_ids(&gone).unwrap();
        mgr.commit_pending_tombstones(table.txn_id(), 0);
        for key in 0..5 {
            for at in (0..=410).step_by(5) {
                let asks = KeyPast {
                    key: (0, key),
                    past: (1, time(at)),
                    began: 2,
                };
                let found = table.first_row_past(&asks, None, Deadline::NONE).unwrap();
                let want = (rows.iter())
                    .find(|(id, held, _)| *held == key && id * 10 > at && !gone.contains(id))
                    .map(|(id, held, _)| (*id, row(*id, *held)));
                let begun = |(id, _): &(i64, Row)| id * 10 - 45 <= at;
                let (found, want) = (found.filter(begun), want.filter(begun));
                assert_eq!(found, want, "case {case}: key {key} past {at}");
            }
        }
    }
}

/// A key history's table, and its key column's side index
fn history() -> (Schema, SideIndexDef) {
    use super::super::side_index::{Component, Domain, KeyKind};
    let schema = SchemaBuilder::new("h")
        .column("key", DataType::Integer, false, false)
        .column("ended", DataType::Timestamp, false, false)
        .column("began", DataType::Timestamp, false, false)
        .build();
    let def = SideIndexDef {
        identity: 1,
        components: smallvec::smallvec![Component {
            column: 0,
            domain: Domain::Integer
        }],
        kind: KeyKind::OrderedI64,
        index_type: crate::core::IndexType::BTree,
    };
    (schema, def)
}

/// Registers a volume of `(id, key, began, ended)` rows read back from its
/// file, with the side file of `history`
fn add_history(
    mgr: &SegmentManager,
    dir: &Path,
    segment_id: u64,
    rows: &[(i64, i64, i64, i64)],
) -> Arc<FrozenVolume> {
    use super::super::io::{read_volume_from_disk, write_volume_to_disk};
    use super::super::secondary::build_side_for;
    use super::super::side_index::schema_entries;

    let (schema, def) = history();
    let time = chrono::DateTime::from_timestamp_nanos;
    let mut builder = VolumeBuilder::with_capacity(&schema, rows.len());
    for &(id, key, began, ended) in rows {
        builder.add_row(
            id,
            &Row::from_values(vec![
                Value::Integer(key),
                Value::Timestamp(time(ended)),
                Value::Timestamp(time(began)),
            ]),
        );
    }
    let volume = builder.finish().unwrap();
    let file_path = write_volume_to_disk(dir, "h", segment_id, &volume).unwrap();
    let targets = schema_entries(std::slice::from_ref(&def));
    let side = build_side_for(&volume, &file_path, segment_id, &targets)
        .unwrap()
        .unwrap();
    let volume = Arc::new(read_volume_from_disk(&file_path).unwrap());
    let meta = SegmentMeta {
        segment_id,
        file_path,
        row_count: rows.len(),
        min_row_id: rows[0].0,
        max_row_id: rows[rows.len() - 1].0,
        schema_version: 0,
        creation_lsn: 0,
        seal_seq: 0,
    };
    mgr.register_segment(segment_id, Arc::clone(&volume), meta, None)
        .unwrap();
    mgr.attach_side(segment_id, side).unwrap();
    volume
}

#[test]
fn a_future_history_version_bounds_an_overlapping_volume_without_answering() {
    let _serial = SERIAL.lock();
    let (schema, def) = history();
    let time = chrono::DateTime::from_timestamp_nanos;
    let dir = tempfile::tempdir().unwrap();
    let mgr = Arc::new(SegmentManager::new("h", None));
    let first = add_history(&mgr, dir.path(), 1, &[(1, 1, 0, 100), (8, 2, 30, 40)]);
    assert!(!first.is_sorted(1));
    assert!(first.columns.resident(1).is_none());
    add_history(&mgr, dir.path(), 2, &[(4, 2, 10, 20), (9, 3, 20, 90)]);
    for side in [Some(def), None] {
        let indexed = side.is_some();
        let mut hot = MockHotTable::new(schema.clone(), Vec::new());
        hot.side = side;
        let table = SegmentedTable::new(Box::new(hot), Arc::clone(&mgr));
        for (at, expected) in [(5, None), (15, Some(4)), (25, None)] {
            let asks = KeyPast {
                key: (0, 2),
                past: (1, time(at)),
                began: 2,
            };
            #[cfg(feature = "test-failpoints")]
            if !indexed && at == 5 {
                crate::storage::failpoints::volume::fail_group_decode(Some((1, 0)));
            }
            let found = table.first_row_past(&asks, None, Deadline::NONE);
            #[cfg(feature = "test-failpoints")]
            crate::storage::failpoints::volume::fail_group_decode(None);
            assert_eq!(
                found.unwrap().map(|(id, _)| id),
                expected,
                "past {at}, indexed {indexed}"
            );
        }
    }
}

/// Past the time a volume is read only for a row id that can leave out a
/// later one: with no later volume, or none whose times and keys the read
/// reaches, it ends there
#[cfg(feature = "test-failpoints")]
#[test]
fn a_history_read_ends_at_its_time_when_no_later_volume_may_hold_the_key() {
    use super::super::column::ROW_GROUP_SIZE;
    use crate::storage::failpoints::volume::{fail_group_decode, thread_index_reads};

    let _serial = SERIAL.lock();
    let (schema, def) = history();
    let last = ROW_GROUP_SIZE as i64 + 1;
    // Only the first row began by the time, and the key is in the second group
    let rows: Vec<_> = (1..=last)
        .map(|id| (id, 1 + i64::from(id == last), id - 1, id))
        .collect();
    let began_later = [(last + 1, 2, last, last + 1)];
    let ended_before = [(last + 1, 2, -2, -1)];
    let other_keys = [(last + 1, 3, 0, last + 1)];
    let may_hold = [(last + 1, 1, 0, last), (last + 2, 3, last, last + 1)];
    let later: [(&[_], bool); 5] = [
        (&[], false),
        (&began_later, false),
        (&ended_before, false),
        (&other_keys, false),
        (&may_hold, true),
    ];
    let mut wrong = Vec::new();
    for (later, reads_on) in later {
        let dir = tempfile::tempdir().unwrap();
        let mgr = Arc::new(SegmentManager::new("h", None));
        add_history(&mgr, dir.path(), 1, &rows);
        if !later.is_empty() {
            add_history(&mgr, dir.path(), 2, later);
        }
        for side in [Some(def.clone()), None] {
            let indexed = side.is_some();
            let mut hot = MockHotTable::new(schema.clone(), Vec::new());
            hot.side = side;
            let table = SegmentedTable::new(Box::new(hot), Arc::clone(&mgr));
            let asks = KeyPast {
                key: (0, 2),
                past: (1, chrono::DateTime::from_timestamp_nanos(0)),
                began: 2,
            };
            let windows = thread_index_reads()["windows"];
            fail_group_decode((!indexed).then_some((0, 1)));
            let found = table.first_row_past(&asks, None, Deadline::NONE);
            fail_group_decode(None);
            let windows = thread_index_reads()["windows"] - windows;
            // Without its side file the read meets the broken group, or none
            let as_expected = match found {
                Ok(None) => windows == u64::from(reads_on) && (indexed || !reads_on),
                Ok(Some(_)) => false,
                Err(ref error) => {
                    !indexed && reads_on && error.to_string().contains("damaged group block")
                }
            };
            if !as_expected {
                let found = found.map(|found| found.map(|(id, _)| id));
                wrong.push(format!(
                    "later {later:?}, indexed {indexed}: {found:?}, {windows} windows"
                ));
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// A walk past its time asks the later volumes once, however many of its
/// row groups are left, not at all with none left, and stops at its deadline
/// while it asks
#[cfg(feature = "test-failpoints")]
#[test]
fn a_history_read_asks_the_later_volumes_once_and_by_its_deadline() {
    use super::super::column::ROW_GROUP_SIZE;
    use crate::common::failpoints::{an_hour_away, keep_deadlines, pass_deadline_after_here};
    use crate::storage::failpoints::volume::take_later_volumes_asked;

    let _serial = SERIAL.lock();
    let _guard = crate::storage::failpoints::guard();
    let (schema, _) = history();
    let last = 3 * ROW_GROUP_SIZE as i64 + 2;
    let dir = tempfile::tempdir().unwrap();
    let mgr = Arc::new(SegmentManager::new("h", None));
    // Only the first row began by time 0, and the key is in the fourth group,
    // in the row before the last
    let rows: Vec<_> = (1..=last)
        .map(|id| (id, 1 + i64::from(id == last - 1), id - 1, id))
        .collect();
    add_history(&mgr, dir.path(), 1, &rows);
    // Five volumes that ended before the time, then one that may hold the key
    for n in 1..=5 {
        add_history(&mgr, dir.path(), 1 + n as u64, &[(last + n, 2, -2, -1)]);
    }
    let may_hold = [(last + 6, 1, 0, last), (last + 7, 3, last, last + 1)];
    add_history(&mgr, dir.path(), 7, &may_hold);
    let table = SegmentedTable::new(Box::new(MockHotTable::new(schema, Vec::new())), mgr);
    let read = |at, deadline| {
        let asks = KeyPast {
            key: (0, 2),
            past: (1, chrono::DateTime::from_timestamp_nanos(at)),
            began: 2,
        };
        take_later_volumes_asked();
        let found = table.first_row_past(&asks, None, deadline);
        (
            found.map(|found| found.is_none()),
            take_later_volumes_asked(),
        )
    };
    let (found, asked) = read(0, Deadline::NONE);
    assert_eq!((found.unwrap(), asked), (true, 6));
    let (found, asked) = read(last - 1, Deadline::NONE);
    assert_eq!((found.unwrap(), asked), (true, 0), "no row past the time");
    // One charge for the hot rows and one for the row at the time, then one
    // for each volume asked
    for charges in 0..=7 {
        pass_deadline_after_here(DeadlineSite::StorageRead, charges);
        let (found, asked) = read(0, an_hour_away());
        assert!(matches!(found, Err(crate::core::Error::QueryCancelled)));
        assert_eq!(asked, charges.saturating_sub(2), "{charges} charges");
    }
    keep_deadlines();
}

/// Of volumes one after another, only the one with the first row past the
/// time is asked for it, and none before every row began
#[test]
fn the_first_row_past_a_time_is_asked_of_one_volume() {
    use crate::storage::failpoints::volume::take_key_versions_asked;
    let schema = SchemaBuilder::new("h")
        .column("id", DataType::Integer, false, false)
        .column("ended", DataType::Timestamp, false, false)
        .column("began", DataType::Timestamp, false, false)
        .build();
    let time = chrono::DateTime::from_timestamp_nanos;
    let mgr = Arc::new(SegmentManager::new("h", None));
    for place in 0..4 {
        let mut builder = VolumeBuilder::with_capacity(&schema, 5);
        let ids = place * 5 + 1..place * 5 + 6;
        for id in ids.clone() {
            // The last is another key's, there from the start
            let (key, began) = match id % 5 {
                0 => (2, 3),
                _ => (1, id * 10 - 9),
            };
            let times = [id * 10, began].map(|at| Value::Timestamp(time(at)));
            let [ended, began] = times;
            builder.add_row(
                id,
                &Row::from_values(vec![Value::Integer(key), ended, began]),
            );
        }
        let meta = SegmentMeta {
            segment_id: place as u64 + 1,
            file_path: PathBuf::from("h.vol"),
            row_count: 5,
            min_row_id: ids.start,
            max_row_id: ids.end - 1,
            schema_version: 0,
            creation_lsn: 0,
            seal_seq: 0,
        };
        let volume = Arc::new(builder.finish().unwrap());
        mgr.register_segment(place as u64 + 1, volume, meta, None)
            .unwrap();
    }
    let hot = MockHotTable::new(schema.clone(), Vec::new());
    let table = SegmentedTable::new(Box::new(hot), Arc::clone(&mgr));
    for (at, id, asked) in [
        (0, None, 0),
        (5, Some(1), 1),
        (75, Some(8), 1),
        (200, None, 0),
    ] {
        let asks = KeyPast {
            key: (0, 1),
            past: (1, time(at)),
            began: 2,
        };
        take_key_versions_asked();
        let found = table.first_row_past(&asks, None, Deadline::NONE).unwrap();
        assert_eq!(found.map(|(id, _)| id), id, "past {at}");
        assert_eq!(take_key_versions_asked(), asked, "past {at}");
    }
}

#[test]
fn sealed_view_does_not_wait_behind_a_queued_seal() {
    let mgr = Arc::new(SegmentManager::new("test", None));
    let held = mgr.acquire_seal_read();
    let writer = {
        let mgr = Arc::clone(&mgr);
        std::thread::spawn(move || drop(mgr.acquire_seal_write()))
    };
    while mgr.try_settled_seal_generation().is_some() {
        std::thread::yield_now();
    }
    let (sent, view) = std::sync::mpsc::channel();
    let estimate = {
        let mgr = Arc::clone(&mgr);
        std::thread::spawn(move || sent.send(sealed_view(mgr).is_some()).unwrap())
    };
    let answer = view.recv_timeout(std::time::Duration::from_secs(2));
    drop(held);
    writer.join().unwrap();
    estimate.join().unwrap();
    assert_eq!(
        answer,
        Ok(false),
        "a seal queued behind a held read leaves the estimate no view"
    );
}

#[test]
fn group_columns_past_the_key_space_decline_before_a_column_is_read() {
    use super::super::writer::{ColSource, ColumnMapping};
    let schema = (0..6)
        .fold(SchemaBuilder::new("t"), |schema, at| {
            schema.column(format!("c{at}"), DataType::Integer, true, at == 0)
        })
        .build();
    let mut builder = VolumeBuilder::with_capacity(&schema, 2000);
    for id in 0..2000 {
        builder.add_row(id, &Row::from_values(vec![Value::Integer(id); 6]));
    }
    let dir = tempfile::tempdir().unwrap();
    let written =
        super::super::io::write_volume_to_disk(dir.path(), "t", 1, &builder.finish().unwrap())
            .unwrap();
    let vol = super::super::io::read_volume_from_disk(&written).unwrap();
    let mapping = ColumnMapping {
        sources: (0..6).map(ColSource::Volume).collect(),
        names: Vec::new(),
        is_identity: true,
    };
    let keys = (0..6).map(GroupBy::column).collect::<Vec<_>>();
    let declined = ManyGroups::of(&vol, &mapping, &schema, &keys).unwrap();
    assert!(declined.is_none(), "2001^6 keys pass u64");
    assert!(
        (0..6).all(|at| vol.columns.resident(at).is_none()),
        "no column is decoded for a declined key"
    );
    assert!(ManyGroups::of(&vol, &mapping, &schema, &keys[1..3])
        .unwrap()
        .is_some());
    assert!(
        vol.columns.resident(1).is_some(),
        "a key that fits reads its columns"
    );
}
