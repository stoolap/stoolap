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

//! A volume's row ids and its column payload are one list: the builder
//! refuses rows out of row id order rather than reorder ids alone.

use stoolap::core::{DataType, Row, SchemaBuilder, Value};
use stoolap::storage::volume::writer::VolumeBuilder;

fn builder_with(rows: &[(i64, &str)]) -> VolumeBuilder {
    let schema = SchemaBuilder::new("t")
        .column("id", DataType::Integer, false, true)
        .column("name", DataType::Text, false, false)
        .build();
    let mut builder = VolumeBuilder::new(&schema);
    for (id, name) in rows {
        builder.add_row(
            *id,
            &Row::from_values(vec![Value::Integer(*id), Value::text(*name)]),
        );
    }
    builder
}

#[test]
fn rows_added_in_row_id_order_keep_their_own_payload() {
    let volume = builder_with(&[(1, "a"), (2, "b"), (3, "c")])
        .finish()
        .unwrap();
    let ids: Vec<i64> = volume.row_ids().unwrap().iter().collect();
    assert_eq!(ids, [1, 2, 3]);
    for (i, id) in ids.iter().enumerate() {
        let row = volume.get_row(i).unwrap();
        assert_eq!(
            row.get(0),
            Some(&Value::Integer(*id)),
            "row {i} is listed under id {id} but carries {row:?}"
        );
    }
}

#[test]
fn rows_added_out_of_row_id_order_are_refused() {
    let err = builder_with(&[(3, "c"), (1, "a"), (2, "b")])
        .finish()
        .err()
        .expect("rows out of row id order were accepted");
    assert!(err.to_string().contains("row id order"), "{err}");
}

#[test]
fn a_repeated_row_id_is_refused() {
    assert!(builder_with(&[(1, "a"), (1, "b")]).finish().is_err());
}

#[test]
fn a_later_chunk_out_of_order_leaves_no_volume_file_behind() {
    use stoolap::storage::volume::seal::seal_and_persist_multi;
    let dir = tempfile::tempdir().unwrap();
    let schema = SchemaBuilder::new("t")
        .column("id", DataType::Integer, false, true)
        .build();
    // Two chunks of 65,536 rows plus two; the last two ids are swapped, so
    // the first chunk is written before the second is refused
    let mut rows: Vec<(i64, Row)> = (1..=65_538)
        .map(|id| (id, Row::from_values(vec![Value::Integer(id)])))
        .collect();
    rows.swap(65_536, 65_537);
    let err = seal_and_persist_multi(&schema, &rows, &dir.path().join("t"), true, 65_536, &[])
        .err()
        .expect("a later chunk out of row id order was accepted");
    assert!(err.to_string().contains("row id order"), "{err}");
    let left: Vec<_> = std::fs::read_dir(dir.path().join("t"))
        .map(|d| d.flatten().map(|e| e.path()).collect())
        .unwrap_or_default();
    assert!(left.is_empty(), "volume files left behind: {left:?}");
}

#[test]
fn a_producer_that_ordered_its_rows_gets_them_located_by_id() {
    let mut builder = builder_with(&[]);
    builder.allow_any_row_order();
    for (id, name) in [(3, "c"), (1, "a"), (2, "b")] {
        builder.add_row(
            id,
            &Row::from_values(vec![Value::Integer(id), Value::text(name)]),
        );
    }
    let volume = builder.finish().unwrap();
    assert_eq!(
        volume.row_ids().unwrap().iter().collect::<Vec<_>>(),
        [3, 1, 2]
    );
    for id in 1..=3 {
        let idx = volume.locate(id).expect("row id not located");
        let row = volume.get_row(idx).unwrap();
        assert_eq!(
            row.get(0),
            Some(&Value::Integer(id)),
            "row {id} carries {row:?}"
        );
    }
    assert_eq!(volume.locate(4), None);
    assert_eq!(volume.locate(0), None);
}

#[test]
fn a_producer_that_ordered_its_rows_may_not_repeat_an_id() {
    let mut builder = builder_with(&[]);
    builder.allow_any_row_order();
    for (id, name) in [(2, "b"), (1, "a"), (2, "c")] {
        builder.add_row(
            id,
            &Row::from_values(vec![Value::Integer(id), Value::text(name)]),
        );
    }
    let err = builder
        .finish()
        .err()
        .expect("a repeated row id was accepted");
    assert!(err.to_string().contains("repeat"), "{err}");
}

#[test]
fn the_permutation_of_an_ordered_producer_is_counted_in_the_metadata_size() {
    let ascending = builder_with(&[(1, "a"), (2, "b"), (4, "c")])
        .finish()
        .unwrap();
    let mut builder = builder_with(&[]);
    builder.allow_any_row_order();
    for (id, name) in [(4, "c"), (1, "a"), (2, "b")] {
        builder.add_row(
            id,
            &Row::from_values(vec![Value::Integer(id), Value::text(name)]),
        );
    }
    let permuted = builder.finish().unwrap();
    // Four bytes per row for the positions sorted by id
    assert_eq!(
        permuted.meta.memory_size(),
        ascending.meta.memory_size() + 3 * 4
    );
}
