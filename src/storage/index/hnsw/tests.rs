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
use crate::functions::scalar::vector::l2_distance_bytes;

#[test]
fn a_cosine_distance_with_a_non_finite_component_is_nan() {
    // 19 components: the wide loop and the remainder both read them
    let finite: Vec<f32> = (1..=19).map(|i| i as f32).collect();
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        for at in [0, 18] {
            let mut vector = finite.clone();
            vector[at] = bad;
            let distance = cosine_distance_f32(&vector, &finite);
            // A positive NaN, which `total_cmp` ranks last on any target
            assert!(
                distance.is_nan() && distance.is_sign_positive(),
                "{bad} at {at}: {distance}"
            );
        }
    }
    assert_eq!(cosine_distance_f32(&[0.0; 19], &finite), 1.0);
    assert!(cosine_distance_f32(&finite, &finite) < 1e-6);
}

fn make_vector_value(data: &[f32]) -> Value {
    Value::vector(data.to_vec())
}

fn extract_bytes(v: &Value) -> &[u8] {
    match v {
        Value::Extension(data) if data.first() == Some(&(DataType::Vector as u8)) => &data[1..],
        _ => panic!("not a vector value"),
    }
}

/// A batch the unique check refuses leaves the graph as it was: the
/// rows whose value has no graph entry stay, and their vectors stay unique
#[test]
fn a_refused_batch_leaves_the_rows_it_would_take_out() {
    {
        let mut index = HnswIndex::new(
            "test_idx".to_string(),
            "test_table".to_string(),
            "embedding".to_string(),
            1,
            2,
            16,
            200,
            64,
            HnswDistanceMetric::L2,
        );
        index.set_unique(true);
        index.add(&[make_vector_value(&[1.0, 0.0])], 1, 1).unwrap();
        index.add(&[make_vector_value(&[2.0, 0.0])], 2, 2).unwrap();
        // Row 1 leaves, row 3 repeats row 2's vector: refused whole
        let null = Value::Null(crate::core::DataType::Null);
        let repeated = make_vector_value(&[2.0, 0.0]);
        let refused = index.add_batch_slice(&[
            (1, std::slice::from_ref(&null)),
            (3, std::slice::from_ref(&repeated)),
        ]);
        assert!(refused.is_err());
        let query = make_vector_value(&[1.0, 0.0]);
        let query = HnswIndex::extract_vector_bytes(&query).unwrap();
        let nearest = index.search_nearest(query, 1, 64);
        assert_eq!(nearest.first().map(|(id, _)| *id), Some(1), "row 1 stays");
        assert!(
            index.add(&[make_vector_value(&[1.0, 0.0])], 4, 4).is_err(),
            "row 1's vector stays unique"
        );
        // An accepted batch does take the row out, and a newcomer may
        // take the departing row's vector in the same batch
        let reused = make_vector_value(&[1.0, 0.0]);
        index
            .add_batch_slice(&[
                (1, std::slice::from_ref(&null)),
                (5, std::slice::from_ref(&reused)),
            ])
            .unwrap_or_else(|e| panic!("the reuse is accepted: {e}"));
        let nearest = index.search_nearest(query, 1, 64);
        assert_eq!(
            nearest.first().map(|(id, _)| *id),
            Some(5),
            "row 5 took the vector"
        );
        assert!(
            index.add(&[make_vector_value(&[1.0, 0.0])], 6, 6).is_err(),
            "the vector is row 5's now"
        );
    }
}

#[test]
fn test_hnsw_basic_search() {
    let index = HnswIndex::new(
        "test_idx".to_string(),
        "test_table".to_string(),
        "embedding".to_string(),
        1,
        3,   // 3 dimensions
        16,  // m
        200, // ef_construction
        64,  // ef_search
        HnswDistanceMetric::L2,
    );

    // Insert 100 vectors with known pattern
    for i in 0..100i64 {
        let v = make_vector_value(&[i as f32, 0.0, 0.0]);
        index.add(&[v], i, i).unwrap();
    }

    // Search for nearest to [50, 0, 0] — should find ids around 50
    let query = make_vector_value(&[50.0, 0.0, 0.0]);
    let query_bytes = extract_bytes(&query);
    let results = index.search_nearest(query_bytes, 5, 64);

    assert_eq!(results.len(), 5);
    // The nearest should be row_id=50 (distance 0)
    assert_eq!(results[0].0, 50);
    assert!(results[0].1 < 0.01); // Near zero distance

    // All top-5 should be close to 50
    for (row_id, _dist) in &results {
        assert!(
            (*row_id - 50).abs() <= 3,
            "row_id {} too far from 50",
            row_id
        );
    }
}

#[test]
fn test_hnsw_delete() {
    let index = HnswIndex::new(
        "test_idx".to_string(),
        "test_table".to_string(),
        "embedding".to_string(),
        1,
        3,
        16,
        200,
        64,
        HnswDistanceMetric::L2,
    );

    for i in 0..50i64 {
        let v = make_vector_value(&[i as f32, 0.0, 0.0]);
        index.add(&[v], i, i).unwrap();
    }

    // Delete node closest to query
    let del_val = make_vector_value(&[25.0, 0.0, 0.0]);
    index.remove(&[del_val], 25, 25).unwrap();

    // Search for [25, 0, 0] — should NOT return row_id=25
    let query = make_vector_value(&[25.0, 0.0, 0.0]);
    let query_bytes = extract_bytes(&query);
    let results = index.search_nearest(query_bytes, 3, 64);

    for (row_id, _) in &results {
        assert_ne!(*row_id, 25, "deleted row should not appear in results");
    }
}

#[test]
fn test_hnsw_recall() {
    // Test that recall is reasonable (>= 80%) for a moderate dataset
    let dims = 16;
    let n = 1000;
    let k = 10;

    let index = HnswIndex::new(
        "test_idx".to_string(),
        "test_table".to_string(),
        "embedding".to_string(),
        1,
        dims,
        16,
        200,
        128, // higher ef_search for recall test
        HnswDistanceMetric::L2,
    );

    // Generate vectors with deterministic pattern
    let vectors: Vec<Vec<f32>> = (0..n)
        .map(|i| (0..dims).map(|d| ((i * 7 + d * 13) as f32).sin()).collect())
        .collect();

    for (i, vec) in vectors.iter().enumerate() {
        let v = make_vector_value(vec);
        index.add(&[v], i as i64, i as i64).unwrap();
    }

    // Query vector
    let query_vec: Vec<f32> = (0..dims)
        .map(|d| ((50 * 7 + d * 13) as f32).sin() + 0.1)
        .collect();
    let query = make_vector_value(&query_vec);
    let query_bytes = extract_bytes(&query);

    // HNSW search
    let hnsw_results = index.search_nearest(query_bytes, k, 128);

    // Brute force ground truth
    let mut distances: Vec<(i64, f64)> = vectors
        .iter()
        .enumerate()
        .map(|(i, v)| {
            let vb = make_vector_value(v);
            let vb_bytes = extract_bytes(&vb);
            let d = l2_distance_bytes(vb_bytes, query_bytes);
            (i as i64, d)
        })
        .collect();
    distances.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
    let ground_truth: Vec<i64> = distances.iter().take(k).map(|(id, _)| *id).collect();

    // Compute recall
    let hnsw_ids: std::collections::HashSet<i64> = hnsw_results.iter().map(|(id, _)| *id).collect();
    let gt_ids: std::collections::HashSet<i64> = ground_truth.iter().cloned().collect();
    let matches = hnsw_ids.intersection(&gt_ids).count();
    let recall = matches as f64 / k as f64;

    assert!(
        recall >= 0.8,
        "HNSW recall too low: {:.1}% (expected >= 80%)",
        recall * 100.0
    );
}

#[test]
fn test_hnsw_batch_build_recall() {
    // Exercises add_batch_slice() which uses the parallel build path when enabled.
    // Uses clustered Gaussian vectors (same pattern as vector_search_bench.rs)
    // with a deterministic LCG to ensure reproducible results across platforms.
    let dims = 32;
    let n = 10_000;
    let k = 10;
    let num_queries = 50;
    let num_clusters = 50;

    let index = HnswIndex::new(
        "test_idx_batch".to_string(),
        "test_table".to_string(),
        "embedding".to_string(),
        1,
        dims,
        16,
        200,
        200,
        HnswDistanceMetric::L2,
    );

    // Deterministic LCG PRNG
    let mut rng: u64 = 42;
    let next_f32 = |state: &mut u64| -> f32 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (*state >> 33) as f32 / (u32::MAX >> 1) as f32 - 1.0
    };

    // Generate cluster centers
    let centers: Vec<Vec<f32>> = (0..num_clusters)
        .map(|c| {
            (0..dims)
                .map(|d| {
                    let base = ((c * 7 + d * 13) as f32).sin() * 3.0;
                    let decay = 1.0 / (1.0 + d as f32 * 0.01);
                    base * decay
                })
                .collect()
        })
        .collect();

    // Generate clustered vectors with deterministic Gaussian noise (Box-Muller)
    let vectors: Vec<Vec<f32>> = (0..n)
        .map(|i| {
            let center = &centers[i % num_clusters];
            center
                .iter()
                .map(|&c| {
                    let u1 = (next_f32(&mut rng).abs() + 1.0) / 2.0; // map to (0, 1]
                    let u1 = u1.max(1e-10);
                    let u2 = (next_f32(&mut rng) + 1.0) / 2.0; // map to [0, 1]
                    let noise = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos();
                    c + noise * 0.5
                })
                .collect()
        })
        .collect();

    let row_ids: Vec<i64> = (0..n as i64).collect();
    let values: Vec<Vec<Value>> = vectors.iter().map(|v| vec![make_vector_value(v)]).collect();
    let entry_refs: Vec<(i64, &[Value])> = row_ids
        .iter()
        .zip(values.iter())
        .map(|(&row_id, vals)| (row_id, vals.as_slice()))
        .collect();

    index.add_batch_slice(&entry_refs).unwrap();

    // Generate query vectors (different seed, same cluster structure with wider noise)
    let mut qrng: u64 = 99999;
    let mut total_recall = 0.0;
    for qi in 0..num_queries {
        let center = &centers[qi % num_clusters];
        let qvec: Vec<f32> = center
            .iter()
            .map(|&c| {
                let u1 = (next_f32(&mut qrng).abs() + 1.0) / 2.0;
                let u1 = u1.max(1e-10);
                let u2 = (next_f32(&mut qrng) + 1.0) / 2.0;
                let noise = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos();
                c + noise * 0.6
            })
            .collect();
        let qval = make_vector_value(&qvec);
        let qbytes = extract_bytes(&qval);

        let hnsw_results = index.search_nearest(qbytes, k, 200);
        let hnsw_ids: std::collections::HashSet<i64> =
            hnsw_results.iter().map(|(id, _)| *id).collect();

        let mut distances: Vec<(i64, f64)> = vectors
            .iter()
            .enumerate()
            .map(|(i, v)| {
                let vb = make_vector_value(v);
                let vb_bytes = extract_bytes(&vb);
                let d = l2_distance_bytes(vb_bytes, qbytes);
                (i as i64, d)
            })
            .collect();
        distances.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
        let gt_ids: std::collections::HashSet<i64> =
            distances.iter().take(k).map(|(id, _)| *id).collect();

        let matches = hnsw_ids.intersection(&gt_ids).count();
        total_recall += matches as f64 / k as f64;
    }

    let avg_recall = total_recall / num_queries as f64;
    assert!(
        avg_recall >= 0.80,
        "HNSW batch-build recall too low: {:.1}% (expected >= 80%)",
        avg_recall * 100.0
    );
}

#[test]
fn test_l2_distance_sq_f32() {
    let a = [1.0f32, 2.0, 3.0];
    let b = [4.0f32, 5.0, 6.0];
    let dist = l2_distance_sq_f32(&a, &b);
    // (4-1)^2 + (5-2)^2 + (6-3)^2 = 9 + 9 + 9 = 27
    assert!((dist - 27.0).abs() < 0.001);
}

#[test]
fn test_as_f32_slice_roundtrip() {
    let floats = [1.0f32, 2.5, -3.0, 4.0];
    let bytes: Vec<u8> = floats.iter().flat_map(|f| f.to_le_bytes()).collect();
    let slice = as_f32_slice(&bytes);
    assert_eq!(slice, &floats);
}

#[test]
fn a_non_finite_query_vector_is_not_searched_in_the_graph() {
    let index = HnswIndex::new(
        "test_idx".to_string(),
        "test_table".to_string(),
        "embedding".to_string(),
        1,
        2,
        16,
        200,
        64,
        HnswDistanceMetric::InnerProduct,
    );
    index.add(&[make_vector_value(&[1.0, 0.0])], 1, 1).unwrap();
    index.add(&[make_vector_value(&[0.0, 1.0])], 2, 2).unwrap();
    for query in [
        [f32::INFINITY, 0.0],
        [f32::NAN, 0.0],
        [0.0, f32::NEG_INFINITY],
    ] {
        let found = Index::search_nearest(&index, &make_vector_value(&query), 1, 64);
        assert!(found.is_none(), "{query:?} gave {found:?}");
    }
    let found = Index::search_nearest(&index, &make_vector_value(&[1.0, 0.0]), 1, 64);
    assert_eq!(
        found.map(|found| found[0].0),
        Some(1),
        "a finite query searches"
    );
}
