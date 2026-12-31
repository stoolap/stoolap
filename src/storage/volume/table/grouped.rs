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

//! Grouped aggregates over the hot rows and the raw arrays of the volumes.

use super::*;

impl SegmentedTable {
    pub(super) fn compute_grouped_aggregates_impl(
        &self,
        keys: &[GroupBy],
        aggregates: &[AggregateCall],
        filter: Option<&dyn Expression>,
        deadline: Deadline,
    ) -> Result<Option<GroupedAggregates>> {
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::volume::note_read("seg.compute_grouped_aggregates");
        // Only a conjunction of comparisons, with a value or of two columns,
        // and of computed conditions runs on the raw arrays
        let (comparisons, column_pairs, conditions) = match filter {
            Some(filter) => match crate::storage::expression::conjunctive_parts(filter) {
                Some((comparisons, pairs, conditions))
                    if !(comparisons.is_empty() && pairs.is_empty() && conditions.is_empty()) =>
                {
                    (comparisons, pairs, conditions)
                }
                _ => return Ok(None),
            },
            None => (Vec::new(), Vec::new(), Vec::new()),
        };

        let schema = self.hot.schema().clone();
        // Each computed condition with the table places of the columns it reads
        let mut computed: Vec<(&ComputedConditionExpr, Vec<usize>)> =
            Vec::with_capacity(conditions.len());
        for condition in conditions {
            let places = (condition.names().iter())
                .map(|name| crate::storage::expression::find_column_index(&schema, name))
                .collect::<Option<Vec<usize>>>();
            match places {
                Some(places) => computed.push((condition, places)),
                None => return Ok(None),
            }
        }
        // Two columns compared are each a number or a timestamp
        let mut pairs: Vec<(usize, crate::core::Operator, usize)> =
            Vec::with_capacity(column_pairs.len());
        for (left, op, right) in column_pairs {
            let index = |name: &str| {
                let at = *schema.column_index_map().get(&name.to_lowercase())?;
                let typed = matches!(
                    schema.columns.get(at)?.data_type,
                    DataType::Integer | DataType::Float | DataType::Timestamp
                );
                typed.then_some(at)
            };
            match (index(left), index(right)) {
                (Some(left), Some(right)) => pairs.push((left, op, right)),
                _ => return Ok(None),
            }
        }

        // --- Type-resolve predicates -----------------------------------------
        // For each comparison, resolve to (schema_col_idx, operator, typed_target).
        // If any comparison cannot be resolved to a typed target, bail out.
        enum TypedTarget {
            Int64(i64),
            Float64(f64),
            DictEq(crate::common::SmartString), // text equality via dictionary lookup
        }
        struct ResolvedPred {
            schema_col_idx: usize,
            op: crate::core::Operator,
            target: TypedTarget,
            // The target as the zone maps hold their bounds
            probe: Value,
        }

        let mut preds: Vec<ResolvedPred> = Vec::with_capacity(comparisons.len());
        for (col_name, op, value) in &comparisons {
            let Some(&col_idx) = schema.column_index_map().get(&col_name.to_lowercase()) else {
                return Ok(None);
            };
            let col_type = schema.columns[col_idx].data_type;
            let target = match (col_type, value) {
                (DataType::Integer, Value::Integer(i)) => TypedTarget::Int64(*i),
                // A float on an integer column, or an integer on a float
                // column, is typed only when the other type holds it exactly
                (DataType::Integer, Value::Float(f)) => {
                    match crate::core::value::cmp_i64_f64(*f as i64, *f) {
                        Some(std::cmp::Ordering::Equal) => TypedTarget::Int64(*f as i64),
                        _ => return Ok(None),
                    }
                }
                // A bound with no stored word is left to the general path
                (DataType::Timestamp, Value::Timestamp(t)) => {
                    match crate::core::value::timestamp_code(t) {
                        Some(code) => TypedTarget::Int64(code),
                        None => return Ok(None),
                    }
                }
                (DataType::Float, Value::Float(f)) => TypedTarget::Float64(*f),
                (DataType::Float, Value::Integer(i)) => {
                    match crate::core::value::lossless_f64_from_i64(*i) {
                        Some(f) => TypedTarget::Float64(f),
                        None => return Ok(None),
                    }
                }
                (DataType::Text, Value::Text(s)) if *op == crate::core::Operator::Eq => {
                    TypedTarget::DictEq(crate::common::SmartString::from(s.as_str()))
                }
                _ => return Ok(None), // unsupported type combination
            };
            let probe = match &target {
                TypedTarget::Int64(word) if col_type == DataType::Timestamp => {
                    super::writer::timestamp_value(*word)
                }
                TypedTarget::Int64(v) => Value::Integer(*v),
                TypedTarget::Float64(v) => Value::Float(*v),
                TypedTarget::DictEq(s) => Value::Text(s.clone()),
            };
            preds.push(ResolvedPred {
                schema_col_idx: col_idx,
                op: *op,
                target,
                probe,
            });
        }

        // The volume stats count rows a snapshot or a view may not see
        self.newest_across_seals(|generation| {
            let cut = self.read_cut();
            if !self.segment_mgr.has_segments() {
                // The rows a WHERE passes in the hot store alone are the scan's to read
                if filter.is_some() {
                    return Ok(Some(None));
                }
                let hot = self.hot.compute_grouped_aggregates(
                    keys,
                    aggregates,
                    None,
                    deadline,
                )?;
                return Ok((!self.seal_moved(generation)).then_some(hot));
            }
            // Bail out: during seal, hot+cold overlap makes aggregation unreliable
            if self.segment_mgr.seal_overlap() > 0 {
                return Ok(Some(None));
            }
            if !typed_aggregates_answer(&schema, aggregates) {
                return Ok(Some(None));
            }
            // A text group column is read by its dictionary ids, an INTEGER
            // or TIMESTAMP one by its integers, a bucket of a TIMESTAMP one
            // by its integers' buckets, a key computed from one of these by
            // its value's, computed once per value; any other is the scan's
            let group_type = |at: usize| schema.columns.get(at).map(|c| c.data_type);
            let keyed = |key: &GroupBy| match key.bucket {
                Some(_) => group_type(key.column) == Some(DataType::Timestamp),
                None => matches!(
                    group_type(key.column),
                    Some(DataType::Text | DataType::Integer | DataType::Timestamp)
                ),
            };
            let group_column = match keys {
                [] => GroupColumn::None,
                [key] if !keyed(key) => return Ok(Some(None)),
                [key] if key.program.is_some() && key.bucket.is_none() => GroupColumn::Many,
                &[GroupBy {
                    column,
                    bucket: Some(bucket),
                    ..
                }] => GroupColumn::Bucket(column, bucket),
                [GroupBy { column, .. }] => match group_type(*column) {
                    Some(DataType::Text) => GroupColumn::Text(*column),
                    _ => GroupColumn::Integer(*column),
                },
                many => match many.iter().all(keyed) {
                    true => GroupColumn::Many,
                    false => return Ok(Some(None)),
                },
            };

            // --- Hot buffer rows -------------------------------------------------
            let mut groups = match group_column {
                GroupColumn::None => GroupedAggregates::global(
                    aggregates.iter().map(|(op, _)| op.template()).collect(),
                ),
                _ => grouped_aggregates(keys, aggregates),
            };
            // The hot rows a WHERE passes are read through the indexes the
            // access rule picks for it, as the statement's scan would
            let plan = filter.and_then(|filter| self.hot.index_plan(filter));
            let access = plan.as_ref().map_or(ScanAccess::Seq, ScanAccess::Index);
            // The statement's read raises the first error of the volumes,
            // oldest first, then of the hot rows: a computed condition's
            // error leaves the statement to that read
            let hot_rows = match self.hot.collect_access_rows(access, filter, deadline) {
                Err(_) if !computed.is_empty() => return Ok(Some(None)),
                hot_rows => hot_rows?,
            };
            #[cfg(feature = "test-failpoints")]
            crate::storage::failpoints::volume::hot_and_cold_reads_split();
            let mut hot_skip: KeySet<i64> =
                KeySet::with_capacity_and_hasher(hot_rows.len().max(1024), Default::default());
            // Runs the hot rows into `groups`, up to the first whose
            // expression fails; false when a bucket rejects a row's value or
            // a key's program fails on it
            fn feed_hot<C: RowCalls + ?Sized>(
                groups: &mut GroupedAggregates,
                keys: &[GroupBy],
                aggregates: &mut C,
                hot_rows: &[(i64, Row)],
                hot_skip: &mut KeySet<i64>,
            ) -> bool {
                let plain = plain_columns(keys);
                // Allocated by the first bucketed or computed row only
                let mut bucketed = Vec::new();
                let mut run = ArgumentRun::default();
                for (row_id, row) in hot_rows {
                    hot_skip.insert(*row_id);
                    let row = row.as_slice();
                    match &plain {
                        Some(columns) => aggregate_row(groups, columns, aggregates, row),
                        None => {
                            let key = (&mut bucketed, &mut run);
                            if !aggregate_bucketed_row(groups, keys, aggregates, row, key) {
                                return false;
                            }
                        }
                    }
                    if aggregates.failed(groups) {
                        break;
                    }
                }
                aggregates.finish(groups);
                true
            }
            let fed = match column_calls(aggregates) {
                Some(mut calls) => match PlainCalls::of(&calls) {
                    Some(mut plain) => {
                        feed_hot(&mut groups, keys, &mut plain, &hot_rows, &mut hot_skip)
                    }
                    None => feed_hot(&mut groups, keys, &mut calls[..], &hot_rows, &mut hot_skip),
                },
                None => {
                    let mut calls = ExpressionCalls::new(aggregates);
                    feed_hot(&mut groups, keys, &mut calls, &hot_rows, &mut hot_skip)
                }
            };
            if !fed {
                return Ok(Some(None));
            }
            // A hot row's expression failed: the volumes are not read, and
            // with a computed condition one of theirs may fail first
            if groups.has_failed() {
                return Ok(Some(computed.is_empty().then_some(groups)));
            }

            // --- Cold volumes (THE FAST PATH) ------------------------------------
            let (tombstones_arc, volumes) = self.cold_volumes(false)?;

            // Physical-predicate and physical-aggregate structs used per volume.
            struct PhysPred<'p> {
                phys_col: usize,
                op: crate::core::Operator,
                target: TypedTarget,
                dict_id: Option<u32>, // resolved dict_id for DictEq (per-volume)
                probe: &'p Value,
            }
            // Two columns of a volume compared, by their physical places
            struct PhysPair {
                left: usize,
                op: crate::core::Operator,
                right: usize,
            }
            // A computed condition with each of its cells: a volume column, or
            // the value a column the volume does not hold reads as
            enum Cell {
                Column(usize),
                Fixed(Value),
            }
            struct PhysComputed<'e> {
                condition: &'e ComputedConditionExpr,
                cells: Vec<Cell>,
            }
            // Whether row `i` passes every computed condition, its cells read
            // into `values`; a condition's error is kept in `part` and the
            // row does not pass. Only FALSE ends the AND, as the statement's
            // does: past an UNKNOWN the conditions after it still run
            #[inline(never)]
            fn computed_pass(
                vol: &FrozenVolume,
                computed: &[PhysComputed<'_>],
                i: usize,
                values: &mut Vec<Value>,
                part: &mut GroupedAggregates,
            ) -> std::io::Result<bool> {
                let mut unknown = false;
                for each in computed {
                    values.clear();
                    for cell in &each.cells {
                        values.push(match cell {
                            Cell::Column(phys) => vol.columns.get(*phys)?.get_value(i),
                            Cell::Fixed(value) => value.clone(),
                        });
                    }
                    match each.condition.answer_cells(values.iter()) {
                        Ok(Some(true)) => {}
                        Ok(Some(false)) => return Ok(false),
                        Ok(None) => unknown = true,
                        Err(error) => {
                            part.fail(error);
                            return Ok(false);
                        }
                    }
                }
                Ok(!unknown)
            }
            // Whether row `i` passes every comparison of two columns, as
            // `sql_compare_op` answers their values
            #[inline(never)]
            fn pairs_pass(vol: &FrozenVolume, pairs: &[PhysPair], i: usize) -> std::io::Result<bool> {
                for pair in pairs {
                    let left = vol.columns.get(pair.left)?.get_value(i);
                    let right = vol.columns.get(pair.right)?.get_value(i);
                    if crate::core::predicate::sql_compare_op(&left, pair.op, &right) != Some(true) {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            // Whether row `i` of `col` passes the predicate
            #[inline(always)]
            fn pred_passes(pp: &PhysPred<'_>, col: &super::column::ColumnData, i: usize) -> bool {
                !col.is_null(i)
                    && match &pp.target {
                        TypedTarget::Int64(target) => compare_i64(col.get_i64(i), *target, pp.op),
                        TypedTarget::Float64(target) => compare_f64(col.get_f64(i), *target, pp.op),
                        TypedTarget::DictEq(_) => {
                            col.get_dict_id(i) == pp.dict_id.unwrap_or(u32::MAX)
                        }
                    }
            }

            // Pre-filter volumes using zone-map metadata to reduce parallel dispatch.
            // Only safe when: (1) the volume has identity column mapping (no schema
            // evolution), and (2) no timestamp predicates (i64 nanos vs Value::Timestamp
            // mismatch in zone maps). Schema-evolved volumes and timestamp predicates
            // are pruned correctly inside the per-volume closure after normalization.
            let comparisons_for_prune: Vec<_> = comparisons
                .iter()
                .copied()
                .filter(|(col_name, _, _)| {
                    schema
                        .column_index_map()
                        .get(&col_name.to_lowercase())
                        .and_then(|&idx| schema.columns.get(idx))
                        .is_none_or(|col| col.data_type != DataType::Timestamp)
                })
                .collect();
            // Whether the volume's zone maps let a row pass every predicate
            fn zones_may_pass(
                vol: &FrozenVolume,
                mapping: &super::writer::ColumnMapping,
                preds: &[ResolvedPred],
            ) -> bool {
                preds.iter().all(|pred| {
                    let Some(super::writer::ColSource::Volume(phys)) =
                        mapping.sources.get(pred.schema_col_idx)
                    else {
                        return true;
                    };
                    let Some(zm) = vol.meta.zone_maps.get(*phys) else {
                        return true;
                    };
                    let nans = vol.meta.nan_count(*phys) != Some(0);
                    match pred.op {
                        crate::core::Operator::Eq => zm.may_contain_eq(&pred.probe, nans),
                        crate::core::Operator::Gt | crate::core::Operator::Gte => {
                            zm.may_contain_gte(&pred.probe, nans)
                        }
                        crate::core::Operator::Lt | crate::core::Operator::Lte => {
                            zm.may_contain_lte(&pred.probe, nans)
                        }
                        _ => true,
                    }
                })
            }
            let bloom_hashes = Self::precompute_bloom_hashes(&comparisons_for_prune);
            let mut pruned_volumes = Vec::with_capacity(volumes.len());
            for volume in volumes.iter() {
                if !zones_may_pass(&volume.1.volume, &volume.1.mapping, &preds) {
                    continue;
                }
                if comparisons_for_prune.is_empty()
                    || !volume.1.mapping.is_identity
                    || !Self::prune_volume(
                        &volume.1.volume,
                        &volume.1.mapping,
                        &comparisons_for_prune,
                        &bloom_hashes,
                        true,
                    )?
                    .0
                {
                    pruned_volumes.push(volume);
                }
            }
            let volumes = pruned_volumes;
            // As the general read: the hot rows read above and the pending
            // tombstones hide sealed copies, the committed tombstones the rest
            if !volumes.is_empty() {
                self.segment_mgr
                    .insert_pending_tombstones_into(self.pending(), &mut hot_skip);
            }
            if self.seal_moved(generation) {
                return Ok(None);
            }

            // --- Per-volume accumulation closure -----------------------------------
            // Extracted so both sequential and parallel paths share one implementation.
            // Returns Some(volume's run) on success, None to skip (pruned / dict miss).
            // Sets `bail` to true on schema mismatch (caller must check after collect).
            let bail = std::sync::atomic::AtomicBool::new(false);
            // A volume's expression failed: the volumes not begun are not read
            let failed = std::sync::atomic::AtomicBool::new(false);
            // The `ProofPath`s the volumes took, a bit each, which the groups
            // carry to the caller that answers from them
            let proofs = std::sync::atomic::AtomicU32::new(0);
            let hidden =
                &Self::hidden_in(tombstones_arc, hot_skip, volumes.iter().map(|(_, cs)| cs));
            // A side file over a key the comparisons bound names the only rows
            // the calls must look at, each read from its row group
            let walk_asks = self.side_asks(&comparisons);
            // An expression in a call: its volumes take the inputs that compute it
            let expressions = aggregates.iter().any(|(_, input)| input.column().is_none());
            // A walk answers the one group of calls that each read one column
            let walk_answers = matches!(group_column, GroupColumn::None)
                && aggregates
                    .iter()
                    .all(|(op, input)| walk_column(*op, input).is_some());
            // Each volume's run starts from this empty one
            let empty = groups.empty_like();
            // Parallel or sequential volume processing.
            // Only use rayon when total cold rows justify the scheduling overhead.
            let _total_cold_rows: usize =
                volumes.iter().map(|(_, cs)| cs.volume.meta.row_count).sum();
            #[cfg(feature = "parallel")]
            let parallel = volumes.len() >= 4 && _total_cold_rows >= 100_000;
            #[cfg(not(feature = "parallel"))]
            let parallel = false;
            // Each volume's side-file decision other than a scan, made before
            // any volume is read; a decision may read the side file's pages
            let decide = |(id, cs): &(u64, super::manifest::ColdSegment)| {
                deadline.check()?;
                Ok(match self.side_decision(cs, &walk_asks)? {
                    SideDecision::Scan => None,
                    decision => Some((*id, decision)),
                })
            };
            let decided: KeyMap<u64, SideDecision> = match (preds.is_empty(), parallel) {
                (true, _) => KeyMap::default(),
                #[cfg(feature = "parallel")]
                (false, true) => {
                    use rayon::prelude::*;
                    let decided: Vec<_> =
                        volumes.par_iter().map(|v| decide(v)).collect::<Result<_>>()?;
                    decided.into_iter().flatten().collect()
                }
                (false, _) => volumes
                    .iter()
                    .map(|v| decide(v))
                    .collect::<Result<Vec<_>>>()?
                    .into_iter()
                    .flatten()
                    .collect(),
            };
            // A volume that would walk where the walk cannot answer sends the
            // statement to the scan before any volume's rows are read
            if !walk_answers
                && decided
                    .values()
                    .any(|decision| matches!(decision, SideDecision::Walk(_)))
            {
                return Ok(Some(None));
            }

            let process_volume =|(id, cs): &(u64, super::manifest::ColdSegment)| -> Result<
                Option<GroupedAggregates>,
            > {
                    if bail.load(std::sync::atomic::Ordering::Relaxed)
                        || failed.load(std::sync::atomic::Ordering::Relaxed)
                    {
                        return Ok(None);
                    }
                    let vol = &cs.volume;
                    let mapping = &cs.mapping;
                    let walk = match decided.get(id) {
                        None | Some(SideDecision::Scan) => None,
                        Some(SideDecision::Empty) => return Ok(None),
                        Some(SideDecision::Walk(plan)) => start_walk(plan)?,
                    };

                    // Resolve predicates to physical column indices via mapping.
                    // A walk compares a text by its value, its dictionary unsearched
                    // The scan leaves out one its zone map shows every row passes
                    let mut phys_preds: Vec<PhysPred<'_>> = Vec::with_capacity(preds.len());
                    let mut skip_volume = false;

                    for pred in &preds {
                        if pred.schema_col_idx >= mapping.sources.len() {
                            bail.store(true, std::sync::atomic::Ordering::Relaxed);
                            return Ok(None);
                        }
                        match &mapping.sources[pred.schema_col_idx] {
                            super::writer::ColSource::Volume(phys_idx) => {
                                if walk.is_none()
                                    && vol.meta.all_pass(*phys_idx, pred.op, &pred.probe)
                                {
                                    ProofPath::Condition.took(&proofs);
                                    continue;
                                }
                                let dict_id = if let (TypedTarget::DictEq(s), None) =
                                    (&pred.target, &walk)
                                {
                                    match vol.get_column_dictionary(*phys_idx)? {
                                        Some(dict) => {
                                            match dict
                                                .iter()
                                                .position(|entry| entry.as_str() == s.as_str())
                                            {
                                                Some(pos) => Some(pos as u32),
                                                None => {
                                                    skip_volume = true;
                                                    break;
                                                }
                                            }
                                        }
                                        None => {
                                            bail.store(true, std::sync::atomic::Ordering::Relaxed);
                                            return Ok(None);
                                        }
                                    }
                                } else {
                                    None
                                };
                                phys_preds.push(PhysPred {
                                    phys_col: *phys_idx,
                                    op: pred.op,
                                    target: match &pred.target {
                                        TypedTarget::Int64(v) => TypedTarget::Int64(*v),
                                        TypedTarget::Float64(v) => TypedTarget::Float64(*v),
                                        TypedTarget::DictEq(s) => TypedTarget::DictEq(s.clone()),
                                    },
                                    dict_id,
                                    probe: &pred.probe,
                                });
                            }
                            super::writer::ColSource::Default(val) => {
                                let passes = match (&pred.target, val) {
                                    (TypedTarget::Int64(target), Value::Integer(def)) => {
                                        compare_i64(*def, *target, pred.op)
                                    }
                                    (TypedTarget::Int64(target), Value::Timestamp(t)) => {
                                        let def_nanos =
                                            crate::core::value::timestamp_code(t).unwrap_or(0);
                                        compare_i64(def_nanos, *target, pred.op)
                                    }
                                    (TypedTarget::Float64(target), Value::Float(def)) => {
                                        compare_f64(*def, *target, pred.op)
                                    }
                                    (TypedTarget::Float64(target), Value::Integer(def)) => {
                                        let ord =
                                            crate::core::value::total_cmp_i64_f64(*def, *target);
                                        compare_i64(ord as i64, 0, pred.op)
                                    }
                                    (TypedTarget::DictEq(s), Value::Text(def)) => {
                                        s.as_str() == def.as_str()
                                    }
                                    _ => false,
                                };
                                if !passes {
                                    skip_volume = true;
                                    break;
                                }
                            }
                        }
                    }
                    if skip_volume {
                        return Ok(None);
                    }
                    let mut phys_pairs: Vec<PhysPair> = Vec::with_capacity(pairs.len());
                    for &(left, op, right) in &pairs {
                        use super::writer::ColSource::Volume;
                        match (mapping.sources.get(left), mapping.sources.get(right)) {
                            (Some(Volume(left)), Some(Volume(right))) => {
                                phys_pairs.push(PhysPair {
                                    left: *left,
                                    op,
                                    right: *right,
                                })
                            }
                            // A column the volume does not hold is the scan's to read
                            _ => {
                                bail.store(true, std::sync::atomic::Ordering::Relaxed);
                                return Ok(None);
                            }
                        }
                    }
                    let mut phys_computed: Vec<PhysComputed<'_>> = Vec::with_capacity(computed.len());
                    for (condition, places) in &computed {
                        let mut cells = Vec::with_capacity(places.len());
                        for &place in places {
                            use super::writer::ColSource::{Default, Volume};
                            cells.push(match mapping.sources.get(place) {
                                Some(Volume(phys)) => Cell::Column(*phys),
                                Some(Default(value)) => Cell::Fixed(value.clone()),
                                None => {
                                    bail.store(true, std::sync::atomic::Ordering::Relaxed);
                                    return Ok(None);
                                }
                            });
                        }
                        phys_computed.push(PhysComputed { condition, cells });
                    }

                    // Row-group skip decisions
                    let row_group_skips: Vec<bool> = if !phys_preds.is_empty() {
                        vol.meta
                            .row_groups
                            .iter()
                            .map(|rg| {
                                for pp in &phys_preds {
                                    if pp.phys_col >= rg.zone_maps.len() {
                                        continue;
                                    }
                                    let zm = &rg.zone_maps[pp.phys_col];
                                    let nans = vol.meta.nan_count(pp.phys_col) != Some(0);
                                    let dominated = match pp.op {
                                        crate::core::Operator::Eq => {
                                            !zm.may_contain_eq(pp.probe, nans)
                                        }
                                        crate::core::Operator::Gt | crate::core::Operator::Gte => {
                                            !zm.may_contain_gte(pp.probe, nans)
                                        }
                                        crate::core::Operator::Lt | crate::core::Operator::Lte => {
                                            !zm.may_contain_lte(pp.probe, nans)
                                        }
                                        _ => false,
                                    };
                                    if dominated {
                                        return true;
                                    }
                                }
                                false
                            })
                            .collect()
                    } else {
                        Vec::new()
                    };

                    // `scan` with the inputs the calls need: an expression
                    // takes inputs of its own, so the column calls' loop keeps
                    // the plain ones
                    #[allow(clippy::type_complexity)]
                    // What a volume's rows are tested by: its predicates, the
                    // row groups they skip and the rows shown
                    type VolumeRows<'r, 'e> = (
                        &'r [PhysPred<'e>],
                        &'r [PhysPair],
                        &'r [PhysComputed<'e>],
                        &'r [bool],
                        &'r ShownRows,
                        Deadline,
                    );
                    fn scan_as<'v, K: GroupOf>(
                        expressions: bool,
                        calls: (&'v FrozenVolume, &super::writer::ColumnMapping, &[AggregateCall]),
                        rows: VolumeRows<'_, '_>,
                        key: K,
                        part: &mut GroupedAggregates,
                    ) -> Result<bool> {
                        match expressions {
                            true => scan::<K, RichInputs<'v>>(calls, rows, key, part),
                            false => scan::<K, Vec<ColdInput<'v>>>(calls, rows, key, part),
                        }
                    }
                    // Feeds each shown row that passes to the calls of its
                    // group, built once per kind of key; false when the
                    // volume lacks a call's column and the statement reads the rows
                    fn scan<'v, K: GroupOf, In: VolumeInputs<'v>>(
                        (vol, mapping, aggregates): (
                            &'v FrozenVolume,
                            &super::writer::ColumnMapping,
                            &[AggregateCall],
                        ),
                        (preds, pairs, computed, skips, shown, deadline): VolumeRows<'_, '_>,
                        key: K,
                        part: &mut GroupedAggregates,
                    ) -> Result<bool> {
                        let row_count = vol.meta.row_count;
                        let rg_size = vol.meta.group_rows;
                        // The calls' inputs are resolved at the first row that passes
                        let mut state: (K, Option<In>) = (key, None);
                        let mut candidates: Vec<usize> = Vec::new();
                        for gi in 0..row_count.div_ceil(rg_size) {
                            if skips.get(gi) == Some(&true) {
                                continue;
                            }
                            let g_start = gi * rg_size;
                            let g_end = ((gi + 1) * rg_size).min(row_count);
                            deadline.charge(DeadlineSite::StorageAggregate, g_end - g_start)?;

                            // Dictionary equalities are answered for the whole group in
                            // one pass over the raw ids; the other predicates run per
                            // surviving row
                            let dict_preds: smallvec::SmallVec<[super::column::DictFilter<'_>; 4]> =
                                preds
                                    .iter()
                                    .filter(|pp| matches!(pp.target, TypedTarget::DictEq(_)))
                                    .map(|pp| {
                                        Ok((
                                            vol.columns.get(pp.phys_col)?,
                                            g_start,
                                            pp.dict_id.unwrap_or(u32::MAX),
                                        ))
                                    })
                                    .collect::<std::io::Result<_>>()?;
                            candidates.clear();
                            let prefiltered = !dict_preds.is_empty()
                                && super::column::ColumnData::dict_matching_offsets(
                                    &dict_preds,
                                    g_end - g_start,
                                    &mut candidates,
                                )
                                .is_some();
                            let calls = (vol, mapping, aggregates);
                            let rows = (preds, pairs, prefiltered, shown);
                            let fed = match shown.0.as_deref() {
                                _ if prefiltered => feed(
                                    candidates.iter().map(|&at| g_start + at),
                                    calls,
                                    (rows, computed),
                                    state,
                                    part,
                                )?,
                                None => feed(g_start..g_end, calls, (rows, computed), state, part)?,
                                Some(bits) => feed(
                                    ShownPositions::within(bits, g_start..g_end),
                                    calls,
                                    (rows, computed),
                                    state,
                                    part,
                                )?,
                            };
                            let Some(mut fed) = fed else {
                                return Ok(false);
                            };
                            if fed.0.failed() {
                                return Ok(false);
                            }
                            // A row's expression failed: the statement fails with it
                            if let Some(error) = fed.1.as_mut().and_then(In::take_error) {
                                part.fail(error);
                                return Ok(true);
                            }
                            if part.has_failed() {
                                return Ok(true);
                            }
                            state = fed;
                        }
                        Ok(true)
                    }
                    // The rows of one row group, out of line and with the key
                    // and the inputs its own, so the loop keeps them in
                    // registers; they come back for the next row group
                    #[inline(never)]
                    #[allow(clippy::type_complexity)]
                    fn feed<'v, K: GroupOf, In: VolumeInputs<'v>>(
                        positions: impl Iterator<Item = usize>,
                        (vol, mapping, aggregates): (
                            &'v FrozenVolume,
                            &super::writer::ColumnMapping,
                            &[AggregateCall],
                        ),
                        ((preds, pairs, prefiltered, shown), computed): (
                            (&[PhysPred], &[PhysPair], bool, &ShownRows),
                            &[PhysComputed<'_>],
                        ),
                        (mut key, inputs): (K, Option<In>),
                        part: &mut GroupedAggregates,
                    ) -> Result<Option<(K, Option<In>)>> {
                        // Whether row `i` is shown and passes every predicate
                        #[inline(always)]
                        fn passes(
                            vol: &FrozenVolume,
                            (preds, pairs, prefiltered, shown): (&[PhysPred], &[PhysPair], bool, &ShownRows),
                            i: usize,
                        ) -> std::io::Result<bool> {
                            if !shown.has(i) {
                                return Ok(false);
                            }
                            for pp in preds {
                                if prefiltered && matches!(pp.target, TypedTarget::DictEq(_)) {
                                    continue;
                                }
                                if !pred_passes(pp, vol.columns.get(pp.phys_col)?, i) {
                                    return Ok(false);
                                }
                            }
                            Ok(pairs.is_empty() || pairs_pass(vol, pairs, i)?)
                        }
                        let rows = (preds, pairs, prefiltered, shown);
                        // The cells of the computed conditions at one row
                        let mut values = Vec::new();
                        let mut positions = positions;
                        let mut inputs = match inputs {
                            Some(inputs) => inputs,
                            None => loop {
                                let Some(i) = positions.next() else {
                                    return Ok(Some((key, None)));
                                };
                                if !passes(vol, rows, i)? {
                                    continue;
                                }
                                if !computed_pass(vol, computed, i, &mut values, part)? {
                                    if part.has_failed() {
                                        return Ok(Some((key, None)));
                                    }
                                    continue;
                                }
                                let Some(mut inputs) = In::resolve(vol, mapping, aggregates)? else {
                                    return Ok(None);
                                };
                                match key.group(part, i) {
                                    Some(group) => inputs.feed_in(part, group, i),
                                    None if key.failed() => {
                                        inputs.finish(part);
                                        return Ok(Some((key, Some(inputs))));
                                    }
                                    None => {}
                                }
                                break inputs;
                            },
                        };
                        // A new key past the group cap drops its row; a
                        // failed row ends the rows before another group is
                        // made, and a failed key the volume's rows
                        if preds.is_empty() && pairs.is_empty() && computed.is_empty() {
                            for i in positions.filter(|&i| shown.has(i)) {
                                if inputs.stopped() {
                                    break;
                                }
                                match key.group(part, i) {
                                    Some(group) => inputs.feed_in(part, group, i),
                                    None if key.failed() => break,
                                    None => {}
                                }
                            }
                        } else if computed.is_empty() {
                            for i in positions {
                                if inputs.stopped() {
                                    break;
                                }
                                if !passes(vol, rows, i)? {
                                    continue;
                                }
                                match key.group(part, i) {
                                    Some(group) => inputs.feed_in(part, group, i),
                                    None if key.failed() => break,
                                    None => {}
                                }
                            }
                        } else {
                            for i in positions {
                                if inputs.stopped() || part.has_failed() {
                                    break;
                                }
                                if !passes(vol, rows, i)?
                                    || !computed_pass(vol, computed, i, &mut values, part)?
                                {
                                    continue;
                                }
                                match key.group(part, i) {
                                    Some(group) => inputs.feed_in(part, group, i),
                                    None if key.failed() => break,
                                    None => {}
                                }
                            }
                        }
                        inputs.finish(part);
                        Ok(Some((key, Some(inputs))))
                    }
                    // The side file names the candidates; each passes every
                    // predicate, read from its row group, before the calls
                    // read it there. Out of line, so the scan below is built without it
                    #[inline(never)]
                    #[allow(clippy::too_many_arguments)]
                    fn walk_candidates<'v>(
                        table: &SegmentedTable,
                        cs: &'v super::manifest::ColdSegment,
                        (preds, pairs, computed): (&[PhysPred], &[PhysPair], &[PhysComputed<'_>]),
                        walk: &mut super::secondary::SideWalk,
                        (tombstones, hot_skip, cut, deadline): (
                            &TombstoneSet,
                            &KeySet<i64>,
                            &CommitCut,
                            Deadline,
                        ),
                        (mapping, aggregates, bail): (
                            &super::writer::ColumnMapping,
                            &[AggregateCall],
                            &std::sync::atomic::AtomicBool,
                        ),
                        part: &mut GroupedAggregates,
                    ) -> Result<bool> {
                        type Held = Option<(usize, Arc<super::column::ColumnData>)>;
                        // Column `col` at row `i`: decoded whole, or its row group, kept in `held`
                        fn at<'h>(
                            vol: &'h FrozenVolume,
                            held: &'h mut Held,
                            col: usize,
                            i: usize,
                            shift: u32,
                        ) -> Result<(&'h super::column::ColumnData, usize)> {
                            if let Some(column) = vol.columns.resident(col) {
                                return Ok((column, i));
                            }
                            let group = i >> shift;
                            if held.as_ref().is_none_or(|(at, _)| *at != group) {
                                let store = vol.columns.compressed_store().ok_or_else(|| {
                                    crate::core::Error::internal("column data is not loaded")
                                })?;
                                *held = Some((group, store.group_column(col, group)?));
                            }
                            match held {
                                Some((_, column)) => Ok((column, i - (group << shift))),
                                None => Err(crate::core::Error::internal("no row group held")),
                            }
                        }
                        let vol: &'v FrozenVolume = &cs.volume;
                        let row_ids = vol.row_ids()?;
                        let shift = vol.meta.group_shift();
                        // A call fixed for every row, or the volume column it reads
                        enum Call<'v> {
                            Fixed(ColdInput<'v>),
                            Column(usize, Held),
                        }
                        let mut held: Vec<Held> = vec![None; preds.len()];
                        let mut pair_held: Vec<(Held, Held)> = vec![(None, None); pairs.len()];
                        let mut computed_held: Vec<Vec<Held>> =
                            computed.iter().map(|each| vec![None; each.cells.len()]).collect();
                        let mut values = Vec::new();
                        let mut calls: Option<(usize, Vec<Call<'v>>)> = None;
                        while let Some(i) = walk.next_position().map_err(side_error)? {
                            deadline.charge(DeadlineSite::StorageAggregate, 1)?;
                            if !table.shows_cold_row(cs, i, row_ids.at(i), tombstones, hot_skip, cut) {
                                continue;
                            }
                            let mut all_pass = true;
                            for (pp, held) in preds.iter().zip(held.iter_mut()) {
                                let (column, local) = at(vol, held, pp.phys_col, i, shift)?;
                                // A text left unsearched in the dictionary compares by value
                                let passes = match (&pp.target, pp.dict_id) {
                                    (TypedTarget::DictEq(text), None) => {
                                        !column.is_null(local)
                                            && column.get_str(local) == text.as_str()
                                    }
                                    _ => pred_passes(pp, column, local),
                                };
                                if !passes {
                                    all_pass = false;
                                    break;
                                }
                            }
                            // Two columns compared, each read from its row group
                            for (pair, (left_held, right_held)) in pairs.iter().zip(pair_held.iter_mut()) {
                                if !all_pass {
                                    break;
                                }
                                let (left, local) = at(vol, left_held, pair.left, i, shift)?;
                                let left = left.get_value(local);
                                let (right, local) = at(vol, right_held, pair.right, i, shift)?;
                                let right = right.get_value(local);
                                all_pass = crate::core::predicate::sql_compare_op(&left, pair.op, &right)
                                    == Some(true);
                            }
                            // A computed condition, its cells read from their row
                            // groups; past an UNKNOWN the conditions after it run
                            let mut unknown = false;
                            for (each, held) in computed.iter().zip(computed_held.iter_mut()) {
                                if !all_pass {
                                    break;
                                }
                                values.clear();
                                for (cell, held) in each.cells.iter().zip(held.iter_mut()) {
                                    values.push(match cell {
                                        Cell::Column(phys) => {
                                            let (column, local) = at(vol, held, *phys, i, shift)?;
                                            column.get_value(local)
                                        }
                                        Cell::Fixed(value) => value.clone(),
                                    });
                                }
                                match each.condition.answer_cells(values.iter()) {
                                    Ok(None) => unknown = true,
                                    Ok(answer) => all_pass = answer == Some(true),
                                    Err(error) => {
                                        part.fail(error);
                                        return Ok(true);
                                    }
                                }
                            }
                            if !all_pass || unknown {
                                continue;
                            }
                            if calls.is_none() {
                                let mut resolved = Vec::with_capacity(aggregates.len());
                                for (op, input) in aggregates {
                                    let op = *op;
                                    let Some(col_idx) = walk_column(op, input) else {
                                        bail.store(true, std::sync::atomic::Ordering::Relaxed);
                                        return Ok(false);
                                    };
                                    resolved.push(match (op, mapping.sources.get(col_idx)) {
                                        (AggregateOp::CountStar, _) => Call::Fixed(ColdInput::Star),
                                        (_, Some(super::writer::ColSource::Volume(phys))) => {
                                            Call::Column(*phys, None)
                                        }
                                        (_, Some(super::writer::ColSource::Default(value))) => {
                                            Call::Fixed(ColdInput::Default(value.clone()))
                                        }
                                        (_, None) => {
                                            bail.store(true, std::sync::atomic::Ordering::Relaxed);
                                            return Ok(false);
                                        }
                                    });
                                }
                                let Some(group) = part.group(&[] as &[Value]) else {
                                    return Ok(false);
                                };
                                calls = Some((group, resolved));
                            }
                            let Some((group, calls)) = calls.as_mut() else {
                                continue;
                            };
                            let runs = part.aggregates(*group);
                            for (k, call) in calls.iter_mut().enumerate() {
                                let run = &mut runs[k..=k];
                                match call {
                                    Call::Fixed(input) => {
                                        accumulate_columnar(run, std::slice::from_ref(input), 0)
                                    }
                                    Call::Column(column, held) => {
                                        let (data, local) = at(vol, held, *column, i, shift)?;
                                        let input = ColdInput::of(aggregates[k].0, data);
                                        accumulate_columnar(run, std::slice::from_ref(&input), local);
                                    }
                                }
                            }
                        }
                        Ok(true)
                    }
                    let mut part = empty.empty_like();
                    if let Some(mut walk) = walk {
                        let view = (&hidden.tombstones, &hidden.others, &cut, deadline);
                        let calls = (mapping, aggregates, &bail);
                        let walked = walk_candidates(
                            self,
                            cs,
                            (&phys_preds, &phys_pairs, &phys_computed),
                            &mut walk,
                            view,
                            calls,
                            &mut part,
                        )?;
                        if part.has_failed() {
                            failed.store(true, std::sync::atomic::Ordering::Relaxed);
                        }
                        return Ok(walked.then_some(part));
                    }

                    let shown = ShownRows(self.shown_rows(cs, hidden, &cut, deadline)?);
                    // A volume that shows no row is left with its columns
                    // unread, its rows still charged a row group at a time
                    let rows_shown = |bits: &[u64]| shown_count(bits, vol.meta.row_count);
                    if shown.0.as_deref().is_some_and(|bits| rows_shown(bits) == 0) {
                        for rows in row_groups(0..vol.meta.row_count) {
                            deadline.charge(DeadlineSite::StorageAggregate, rows.len())?;
                        }
                        return Ok(None);
                    }
                    // Every row shown and none left to test: the one group's
                    // calls are answered by the volume's statistics
                    if phys_preds.is_empty()
                        && phys_pairs.is_empty()
                        && phys_computed.is_empty()
                        && shown.0.is_none()
                        && matches!(group_column, GroupColumn::None)
                        && let Some(runs) = runs_from_stats(vol, mapping, aggregates)
                        && let Some(group) = part.group(&[] as &[Value])
                    {
                        deadline.charge(DeadlineSite::StorageAggregate, 1)?;
                        for (run, of_volume) in part.aggregates(group).iter_mut().zip(runs) {
                            *run = of_volume;
                        }
                        ProofPath::Statistics.took(&proofs);
                        return Ok(Some(part));
                    }
                    let calls = (&**vol, mapping, aggregates);
                    let rows = (
                        &phys_preds[..],
                        &phys_pairs[..],
                        &phys_computed[..],
                        &row_group_skips[..],
                        &shown,
                        deadline,
                    );
                    // Each row's group: the one group, a value the volume holds
                    // for every row, or the volume's group column read whole
                    let answered = match group_column {
                        GroupColumn::None => scan_as(expressions, calls, rows, FixedGroup(None, None), &mut part)?,
                        GroupColumn::Text(at) | GroupColumn::Integer(at) => {
                            match mapping.sources.get(at) {
                                Some(super::writer::ColSource::Volume(phys)) => {
                                    match (group_column, vol.columns.get(*phys)?) {
                                        (
                                            GroupColumn::Text(_),
                                            super::column::ColumnData::Dictionary {
                                                ids,
                                                dictionary,
                                                nulls,
                                            },
                                        ) => {
                                            let key = TextGroups {
                                                ids,
                                                dictionary,
                                                nulls,
                                                known: vec![u32::MAX; dictionary.len() + 1],
                                            };
                                            scan_as(expressions, calls, rows, key, &mut part)?
                                        }
                                        (GroupColumn::Integer(_), column) => {
                                            let key = IntegerGroups {
                                                column,
                                                known: KeyMap::default(),
                                                null: None,
                                            };
                                            scan_as(expressions, calls, rows, key, &mut part)?
                                        }
                                        _ => false,
                                    }
                                }
                                Some(super::writer::ColSource::Default(value)) => {
                                    scan_as(expressions, calls, rows, FixedGroup(Some(value), None), &mut part)?
                                }
                                None => false,
                            }
                        }
                        GroupColumn::Bucket(at, bucket) => match mapping.sources.get(at) {
                            // A bucket is cut on nanoseconds, which a far word
                            // is not: each value is read as its time
                            Some(super::writer::ColSource::Volume(phys))
                                if !vol.meta.words_are_nanos(*phys) =>
                            {
                                match ManyGroups::of(vol, mapping, &schema, keys)? {
                                    Some(key) => scan_as(expressions, calls, rows, key, &mut part)?,
                                    None => false,
                                }
                            }
                            Some(super::writer::ColSource::Volume(phys)) => {
                                let key = BucketGroups::new(vol.columns.get(*phys)?, bucket);
                                scan_as(expressions, calls, rows, key, &mut part)?
                            }
                            Some(super::writer::ColSource::Default(value)) => {
                                match GroupBy::bucketed(bucket, value) {
                                    Some(value) => {
                                        let key = FixedGroup(Some(&value), None);
                                        scan_as(expressions, calls, rows, key, &mut part)?
                                    }
                                    None => false,
                                }
                            }
                            None => false,
                        },
                        GroupColumn::Many => {
                            match ManyGroups::of(vol, mapping, &schema, keys)? {
                                Some(key) => scan_as(expressions, calls, rows, key, &mut part)?,
                                None => false,
                            }
                        }
                    };
                    if !answered {
                        bail.store(true, std::sync::atomic::Ordering::Relaxed);
                        return Ok(None);
                    }
                    if part.has_failed() {
                        failed.store(true, std::sync::atomic::Ordering::Relaxed);
                    }
                    Ok(Some(part))
                };

            // The volumes' runs merge in volume order into the hot rows' run;
            // a FLOAT sum that could pass the range on the way reads the rows
            let merge_in = |groups: &mut GroupedAggregates, part| match part {
                Some(part) if !groups.merges_in_order(&part) => false,
                Some(part) => {
                    groups.merge(part);
                    true
                }
                None => true,
            };
            if parallel {
                #[cfg(feature = "parallel")]
                {
                    use rayon::prelude::*;
                    let parts: Vec<Option<GroupedAggregates>> = volumes
                        .par_iter()
                        .map(|v| process_volume(v))
                        .collect::<Result<_>>()?;
                    if bail.load(std::sync::atomic::Ordering::Relaxed) {
                        return Ok(Some(None));
                    }
                    for part in parts {
                        if !merge_in(&mut groups, part) {
                            return Ok(Some(None));
                        }
                    }
                }
            } else {
                // A serial read merges each volume's run as it is read
                for volume in volumes.iter() {
                    let part = process_volume(volume)?;
                    if bail.load(std::sync::atomic::Ordering::Relaxed)
                        || !merge_in(&mut groups, part)
                    {
                        return Ok(Some(None));
                    }
                }
            }
            // The volumes' first error need not be the oldest volume's
            if failed.load(std::sync::atomic::Ordering::Relaxed) && !computed.is_empty() {
                return Ok(Some(None));
            }
            self.check_cold()?;
            // A run whose last charge read no clock is checked once more
            deadline.check()?;
            groups.mark_read(proofs.into_inner());
            Ok(Some(Some(groups)))
        })
    }
}
