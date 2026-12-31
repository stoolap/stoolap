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
/// The sealed rows' keys under a unique index being built, each with the
/// row holding it
type SealedKeys = ahash::AHashMap<Vec<Value>, i64>;

/// What a volume's built unique index decided for a read: nothing, and the
/// side file decides; no candidate; or the candidates' positions, ascending
pub(super) enum UniqueDecision {
    Pass,
    Empty,
    Positions(Vec<usize>),
}

/// A unique index's schema columns in its order, each with the position of
/// its value in a key over the columns a caller names
pub(super) type UniqueOrder = smallvec::SmallVec<[(usize, usize); 4]>;

/// A unique key a read sets in full: its schema columns and their values,
/// in key order
pub(super) struct UniqueKey<'a> {
    pub(super) columns: smallvec::SmallVec<[usize; 4]>,
    pub(super) values: smallvec::SmallVec<[&'a Value; 4]>,
}

impl SegmentedTable {
    /// The keys of the sealed rows a unique index takes in, each with its
    /// row; two rows holding the same key refuse the index. Read with
    /// commits running and the volumes held by the DDL guard: a commit can
    /// only take a row out of these since, by a tombstone or a hot version.
    /// None when a column is not found
    fn sealed_unique_keys(&self, index_name: &str, columns: &[&str]) -> Result<Option<SealedKeys>> {
        let schema = self.hot.schema();
        let col_indices: Vec<usize> = columns
            .iter()
            .filter_map(|c| {
                schema
                    .columns
                    .iter()
                    .position(|sc| sc.name_lower == c.to_lowercase())
            })
            .collect();
        if col_indices.len() != columns.len() {
            return Ok(None);
        }

        // An index build leaves out every row a published tombstone names,
        // whatever this handle's snapshot: the index holds the newest rows
        let volumes = self.segment_mgr.get_volumes_newest_first()?;
        let ts = self.segment_mgr.tombstone_set();
        let mut seen_values: ahash::AHashMap<Vec<Value>, i64> = ahash::AHashMap::new();

        // Rows a committed hot version shadows. Pending versions do not
        // count, the building transaction's own or one another published
        // before its commit: the index stands whether they commit or roll
        // back, and a rollback brings the sealed row back
        let mut hot_skip: KeySet<i64> =
            KeySet::with_capacity_and_hasher(10_000, Default::default());
        self.hot.collect_committed_row_ids_into(&mut hot_skip);

        for (_, cs) in volumes.iter() {
            let vol = &cs.volume;
            // Use column mapping to translate schema indices to physical volume indices.
            // After DROP COLUMN + ADD COLUMN, schema positions may not match volume layout.
            let mapping = &cs.mapping;
            let row_ids = vol.row_ids()?;
            let Some(start) = (0..vol.meta.row_count).find(|&i| {
                cs.is_visible(i)
                    && !ts.contains_key(&row_ids.at(i))
                    && !hot_skip.contains(&row_ids.at(i))
            }) else {
                continue;
            };
            let physical_columns = col_indices.iter().map(|&ci| match mapping.sources.get(ci) {
                Some(super::writer::ColSource::Volume(phys)) => vol.columns.get(*phys).map(Some),
                _ => Ok(None),
            }).collect::<std::io::Result<smallvec::SmallVec<[Option<&super::column::ColumnData>; 4]>>>()?;
            for (i, rid) in row_ids.iter().enumerate().skip(start) {
                if !cs.is_visible(i) {
                    continue;
                }
                if ts.contains_key(&rid) {
                    continue;
                }
                // Skip rows shadowed by hot buffer or pending transaction changes
                if hot_skip.contains(&rid) {
                    continue;
                }
                let values: Vec<Value> = col_indices
                    .iter()
                    .zip(&physical_columns)
                    .map(|(&ci, col)| {
                        use super::writer::ColSource;
                        if let Some(col) = col {
                            col.get_value(i)
                        } else if let Some(ColSource::Default(v)) = mapping.sources.get(ci) {
                            v.clone()
                        } else {
                            self.column_default(ci)
                        }
                    })
                    .collect();
                if values.iter().any(|v| v.is_null()) {
                    continue;
                }
                if let Some(&existing_rid) = seen_values.get(&values) {
                    return Err(crate::core::Error::UniqueConstraint {
                        index: index_name.to_string(),
                        column: columns.join(", "),
                        value: values.into(),
                        row_id: existing_rid,
                    });
                }
                seen_values.insert(values, rid);
            }
        }
        Ok(Some(seen_values))
    }

    /// Refuses a unique index whose rows `hot`, as the hot store filled it
    /// with commits held off, hold a key of `sealed`: a sealed row counts
    /// while no published tombstone or hot version (its own row's among
    /// them) stands for it now
    fn judge_hot_against_sealed(
        &self,
        index_name: &str,
        columns: &[&str],
        sealed: &SealedKeys,
        hot: &[(i64, Vec<Value>)],
    ) -> Result<()> {
        if hot.is_empty() || sealed.is_empty() {
            return Ok(());
        }
        let ts = self.segment_mgr.tombstone_set();
        // Gathered at the first hot key a sealed row holds
        let mut shadowed: Option<KeySet<i64>> = None;
        for (_, key) in hot {
            if key.iter().any(Value::is_null) {
                continue;
            }
            let Some(&holder) = sealed.get(key) else {
                continue;
            };
            let shadowed = shadowed.get_or_insert_with(|| {
                let mut ids = KeySet::default();
                self.hot.collect_hot_row_ids_into(&mut ids);
                ids
            });
            if !ts.contains_key(&holder) && !shadowed.contains(&holder) {
                return Err(crate::core::Error::UniqueConstraint {
                    index: index_name.to_string(),
                    column: columns.join(", "),
                    value: key.clone().into(),
                    row_id: holder,
                });
            }
        }
        Ok(())
    }

    /// The engine's DDL guard for an index build or a truncate, so the
    /// volumes stay as it reads them: a write conflict when it is held
    /// elsewhere for 2 s, and the schema error when a column changed since
    /// this handle read its schema
    pub(super) fn hold_volumes(&self) -> Result<Option<parking_lot::ReentrantMutexGuard<'_, ()>>> {
        self.hold_volumes_of(&self.segment_mgr)
    }

    /// [`Self::hold_volumes`] through `segment_mgr`, this table's, for a
    /// caller that changes the handle while it holds them
    pub(super) fn hold_volumes_of<'m>(
        &self,
        segment_mgr: &'m SegmentManager,
    ) -> Result<Option<parking_lot::ReentrantMutexGuard<'m, ()>>> {
        let held = segment_mgr
            .hold_volumes(std::time::Duration::from_secs(2))
            .map_err(|()| {
                crate::core::Error::write_conflict(
                    self.name(),
                    None,
                    None,
                    "another change held the database while a change to the table waited for it",
                )
            })?;
        segment_mgr.check_schema_generation(self.schema_generation)?;
        Ok(held)
    }

    /// Builds an index, the volumes held: the hot store fills it with
    /// commits held off and adds the sealed rows to an HNSW index before
    /// adding it. A unique one is judged: the sealed rows' keys are read
    /// with commits running, then the hot rows are judged against them
    pub(super) fn create_judged(
        &self,
        name: &str,
        columns: &[&str],
        is_unique: bool,
        create: impl FnOnce(&mut IndexJudge<'_>) -> Result<()>,
    ) -> Result<()> {
        if !self.segment_mgr.has_segments() {
            return create(&mut IndexJudge::new(&mut |_| Ok(()), false));
        }
        let sealed = match is_unique {
            true => self.sealed_unique_keys(name, columns)?,
            false => None,
        };
        #[cfg(feature = "test-failpoints")]
        if is_unique {
            crate::storage::failpoints::volume::index_sealed_keys_read();
        }
        let mut check = |hot: &[(i64, Vec<Value>)]| match &sealed {
            Some(sealed) => self.judge_hot_against_sealed(name, columns, sealed, hot),
            None => Ok(()),
        };
        let mut fill = |index: &dyn Index| self.fill_hnsw_from_sealed(index);
        create(&mut IndexJudge::new(&mut check, is_unique).filling(&mut fill))
    }

    /// Adds the sealed rows to an HNSW index the hot store filled, with
    /// commits held off: every row as it stands now, so none a published
    /// tombstone or a hot version replaced. The building transaction's own
    /// pending deletes leave the rows in, as a rollback brings them back.
    /// Errors propagate, so a unique HNSW index refuses a sealed duplicate
    fn fill_hnsw_from_sealed(&self, index: &dyn Index) -> Result<()> {
        if index.index_type() != IndexType::Hnsw {
            return Ok(());
        }
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::volume::index_sealed_fill();
        #[cfg(any(test, feature = "test-failpoints"))]
        crate::storage::failpoints::volume::index_filled_from_cold();
        let schema = self.hot.schema();
        let col_indices: Vec<usize> = index
            .column_names()
            .iter()
            .filter_map(|c| {
                schema
                    .columns
                    .iter()
                    .position(|sc| sc.name_lower == c.to_lowercase())
            })
            .collect();
        if col_indices.is_empty() {
            return Ok(());
        }
        let volumes = self.segment_mgr.get_volumes_newest_first()?;
        let ts = self.segment_mgr.tombstone_set();
        let mut hot_ids: KeySet<i64> = KeySet::with_capacity_and_hasher(10_000, Default::default());
        self.hot.collect_hot_row_ids_into(&mut hot_ids);
        let replaced = |rid: i64| ts.contains_key(&rid) || hot_ids.contains(&rid);
        for (_, cs) in volumes.iter() {
            let vol = &cs.volume;
            // Use column mapping to translate schema indices to physical volume indices.
            let mapping = &cs.mapping;
            let row_ids = vol.row_ids()?;
            let Some(start) =
                (0..vol.meta.row_count).find(|&i| cs.is_visible(i) && !replaced(row_ids.at(i)))
            else {
                continue;
            };
            let physical_columns = col_indices.iter().map(|&ci| match mapping.sources.get(ci) {
                Some(super::writer::ColSource::Volume(phys)) => vol.columns.get(*phys).map(Some),
                _ => Ok(None),
            }).collect::<std::io::Result<smallvec::SmallVec<[Option<&super::column::ColumnData>; 4]>>>()?;
            for (i, rid) in row_ids.iter().enumerate().skip(start) {
                if !cs.is_visible(i) || replaced(rid) {
                    continue;
                }
                let values: Vec<Value> = col_indices
                    .iter()
                    .zip(&physical_columns)
                    .map(|(&ci, col)| {
                        use super::writer::ColSource;
                        if let Some(col) = col {
                            col.get_value(i)
                        } else if let Some(ColSource::Default(v)) = mapping.sources.get(ci) {
                            v.clone()
                        } else {
                            self.column_default(ci)
                        }
                    })
                    .collect();
                if !values.iter().any(|v| v.is_null()) {
                    index.add(&values, rid, rid)?;
                }
            }
        }
        Ok(())
    }

    /// Whether no key of `keys` holds more than the scan share of a volume's
    /// rows in `view` by the counts its side file lists, which name every
    /// key the reads refuse by count, so the refusal is found before any
    /// page is read. A volume without a side file or a list (version 4) is
    /// left to the reads. A TEXT key is encoded into `buf`
    pub(super) fn cold_keys_admitted(
        &self,
        view: &super::manifest::ColdSnapshot,
        column: &str,
        keys: &[Value],
        defs: &[SideIndexDef],
        buf: &mut super::secondary::KeyBuffer,
    ) -> Result<bool> {
        let Some(first) = keys.iter().find(|key| !key.is_null()) else {
            return Ok(true);
        };
        let comparisons = [(column, crate::core::Operator::Eq, first)];
        let Some((def, _, _)) = self.side_bounds(&comparisons, defs) else {
            return match self.text_probe_def(column, defs) {
                Some(def) => self.cold_text_keys_admitted(view, def, keys, buf),
                None => Ok(true),
            };
        };
        for (_, cs) in view.volumes() {
            let Some(side) = cs.side_for(def, Capability::Equality) else {
                continue;
            };
            let heavy = side
                .directory()
                .entry(def.identity)
                .and_then(|entry| entry.heavy_keys.as_deref())
                .unwrap_or_default();
            if heavy.is_empty() {
                continue;
            }
            // The share the reads refuse by: of the volume's rows, NULLs too
            let rows = cs.volume.meta.row_count as u64;
            let domain = def.leading().map(|c| c.domain);
            let refused = keys.iter().any(|key| {
                let key = match domain.map(|d| resolve(d, crate::core::Operator::Eq, key)) {
                    Some(Resolved::Key(k)) => k,
                    _ => return false,
                };
                heavy
                    .binary_search_by_key(&key, |(k, _)| *k)
                    .is_ok_and(|at| heavy[at].1 * SIDE_SCAN_SHARE > rows.max(1))
            });
            if refused {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// `cold_keys_admitted` for the TEXT entry `def`
    fn cold_text_keys_admitted(
        &self,
        view: &super::manifest::ColdSnapshot,
        def: &SideIndexDef,
        keys: &[Value],
        buf: &mut super::secondary::KeyBuffer,
    ) -> Result<bool> {
        for (_, cs) in view.volumes() {
            let Some(side) = cs.side_for(def, Capability::Equality) else {
                continue;
            };
            let Some(entry) = side.directory().entry(def.identity) else {
                continue;
            };
            let rows = cs.volume.meta.row_count as u64;
            let refused_by = |key: &[u8]| {
                entry
                    .bytes
                    .heavy()
                    .any(|(stored, count)| stored == key && count * SIDE_SCAN_SHARE > rows.max(1))
            };
            if entry.bytes.heavy().next().is_none() {
                continue;
            }
            for key in keys {
                // A key no page holds is no heavy key; a key the ledger
                // cannot hold is refused as a heavy one is
                if let Value::Text(text) = key {
                    let Some(len) = super::side_index::text_key_len(text.as_bytes()) else {
                        continue;
                    };
                    if !buf.text(text.as_bytes(), len) {
                        return Ok(false);
                    }
                    #[cfg(any(test, feature = "test-failpoints"))]
                    crate::storage::failpoints::volume::text_probe_key_held(buf.reserved_bytes());
                    if refused_by(buf.bytes()) {
                        return Ok(false);
                    }
                }
            }
        }
        Ok(true)
    }

    /// The unique index over exactly `columns`: each of its columns in its
    /// order, with the position of that column's value in a key over
    /// `columns`; None without one
    pub(super) fn unique_over(&self, columns: &[&str]) -> Result<Option<UniqueOrder>> {
        let schema = self.hot.schema();
        let mut found = None;
        self.hot.for_each_unique_non_pk_index(&mut |index| {
            let names = index.column_names();
            if found.is_none() && names.len() == columns.len() {
                found = (names.iter())
                    .map(|name| {
                        let at = columns.iter().position(|column| eq_names(column, name))?;
                        Some((schema.get_column_index(name)?, at))
                    })
                    .collect::<Option<UniqueOrder>>();
            }
            Ok(())
        })?;
        Ok(found)
    }

    /// One key's ids from every volume in `view`, from each volume's built
    /// index over the `unique` columns. Unanswered for a volume whose index
    /// is not built, which a read never builds, and for a value not of its
    /// column's type or of a FLOAT column, whose hash an equal value misses
    pub(super) fn cold_tuple_candidates(
        &self,
        view: &super::manifest::ColdSnapshot,
        unique: &UniqueOrder,
        key: &[Value],
        max: usize,
        out: &mut Vec<i64>,
    ) -> Result<Option<crate::storage::traits::CappedEqual>> {
        use crate::core::DataType;
        use crate::storage::traits::CappedEqual;
        let schema = self.hot.schema();
        let mut unique_key = UniqueKey {
            columns: smallvec::SmallVec::new(),
            values: smallvec::SmallVec::new(),
        };
        for &(col, at) in unique {
            let data_type = schema.columns[col].data_type;
            if key[at].data_type() != data_type || data_type == DataType::Float {
                return Ok(None);
            }
            unique_key.columns.push(col);
            unique_key.values.push(&key[at]);
        }
        let start = out.len();
        for (_, cs) in view.volumes() {
            match self.unique_decision(cs, std::slice::from_ref(&unique_key)) {
                UniqueDecision::Empty => {}
                UniqueDecision::Pass => {
                    out.truncate(start);
                    return Ok(None);
                }
                UniqueDecision::Positions(positions) => {
                    let row_ids = cs.volume.row_ids()?;
                    out.extend(positions.iter().map(|&at| row_ids.at(at)));
                    if out.len() - start > max {
                        out.truncate(start);
                        return Ok(Some(CappedEqual::OverCap));
                    }
                }
            }
        }
        Ok(Some(CappedEqual::Copied))
    }

    /// One key's ids from every volume's side file in `view`, newest volume
    /// first, under the index identities in `scratch`; each volume admitted
    /// as the scan admits it and read through one reader on the caller's
    /// own space, its window the cap left. A volume the side file cannot
    /// serve, or a reader the ledger refuses, leaves the probe unanswered;
    /// a page that fails to read is the statement's error. The ids come
    /// from the resident row id column, so no volume is reloaded here.
    pub(super) fn cold_equality_candidates(
        &self,
        view: &super::manifest::ColdSnapshot,
        column: &str,
        key: &Value,
        max: usize,
        out: &mut Vec<i64>,
        scratch: &mut crate::storage::traits::ProbeScratch,
    ) -> Result<Option<crate::storage::traits::CappedEqual>> {
        use super::secondary::{is_refused, READS};
        use crate::storage::traits::CappedEqual;
        let comparisons = [(column, crate::core::Operator::Eq, key)];
        // A TEXT key is asked as its byte range, encoded into the scratch
        let (def, low, high, text) = match self.side_bounds(&comparisons, &scratch.defs) {
            Some((def, low, high)) => (def, low, high, None),
            None => {
                let Value::Text(text) = key else {
                    return Ok(None);
                };
                let Some(def) = self.text_probe_def(column, &scratch.defs) else {
                    return Ok(None);
                };
                let Some(len) = super::side_index::text_key_len(text.as_bytes()) else {
                    return Ok(None);
                };
                let Some(split) = scratch.key.text_range(text.as_bytes(), len) else {
                    return Ok(None);
                };
                #[cfg(any(test, feature = "test-failpoints"))]
                crate::storage::failpoints::volume::text_probe_key_held(
                    scratch.key.reserved_bytes(),
                );
                (def, 0, 0, Some(split))
            }
        };
        // The bloom filter hashes a value's own bits and type: the key it
        // asks for must be stored exactly so, not as -0.0 for 0.0, as another
        // NaN or as an INTEGER for a FLOAT
        let stored_as_asked = match (def.leading().map(|c| c.domain), key) {
            (Some(Domain::Integer), Value::Integer(_))
            | (Some(Domain::Timestamp), Value::Timestamp(_))
            | (Some(Domain::Text), Value::Text(_))
            | (Some(Domain::Boolean), Value::Boolean(_)) => true,
            (Some(Domain::Float), Value::Float(f)) => *f != 0.0 && !f.is_nan(),
            _ => false,
        };
        let bloom =
            [stored_as_asked.then(|| super::column::ColumnBloomFilter::hash_value_static(key))];
        let keys = match text {
            Some(split) => KeyRange::Bytes {
                lower: &scratch.key.bytes()[..split],
                upper: Some(&scratch.key.bytes()[split..]),
                capability: Capability::Equality,
            },
            None => KeyRange::I64(low, high),
        };
        // A volume no side file stands for leaves the probe unanswered
        // before any volume's pages are read
        scratch.pruned.clear();
        for (_, cs) in view.volumes() {
            // Before the volume's bloom filter, which may be read from its
            // file: the clock is read each time, as a read takes long
            scratch.deadline.check()?;
            let (skip, _, _) =
                Self::prune_volume(&cs.volume, &cs.mapping, &comparisons, &bloom, false)?;
            if !skip
                && (cs.side_for(def, keys.capability()).is_none()
                    || Self::range_misses_nan(cs, def, &keys))
            {
                READS.count(&READS.ineligible, 1);
                return Ok(None);
            }
            scratch.pruned.push(skip);
        }
        let start = out.len();
        for (at, (_, cs)) in view.volumes().enumerate() {
            if scratch.pruned.get(at).copied().unwrap_or(true) {
                continue;
            }
            scratch.deadline.check()?;
            // The reader is built on the space the caller keeps, so the pages
            // are admitted beside what that space does not hold yet
            let left = max - (out.len() - start);
            // The walk reads in windows, so a large `max` needs no larger window
            let window = left.min(super::secondary::SIDE_WINDOW);
            let reserve = super::secondary::reader_bytes(window)
                .saturating_sub(scratch.reader.reserved_bytes());
            let side = match self.side_admits(cs, def, keys, reserve, true)? {
                SideAdmission::Empty => continue,
                SideAdmission::Scan => return Ok(None),
                SideAdmission::Probe(side) => side,
            };
            #[cfg(feature = "test-failpoints")]
            crate::storage::failpoints::volume::equality_probe_reader_taken();
            let mut reader = match side.reader_in(def.identity, window, &mut scratch.reader) {
                Ok(reader) => reader,
                Err(error) if is_refused(&error) => {
                    READS.count(&READS.refused, 1);
                    return Ok(None);
                }
                Err(error) => return Err(side_error(error)),
            };
            READS.count(&READS.probes, 1);
            let range = positions_of(&reader, keys).map_err(side_error)?;
            let count = range.1 - range.0;
            let rows = cs.volume.meta.row_count as u64;
            let refused = if count == 0 {
                READS.count(&READS.misses, 1);
                None
            } else if count * SIDE_SCAN_SHARE > rows.max(1) {
                READS.count(&READS.cost_scans, 1);
                Some(None)
            } else if count as usize > left {
                Some(Some(CappedEqual::OverCap))
            } else {
                None
            };
            if count == 0 || refused.is_some() {
                reader.release_into(&mut scratch.reader);
                match refused {
                    Some(answer) => return Ok(answer),
                    None => continue,
                }
            }
            READS.count(&READS.candidates, count);
            reader.walk(range);
            let row_ids = cs.volume.row_ids()?;
            let mut served = 0u64;
            while let Some(window) = reader.next_window().map_err(side_error)? {
                READS.count(&READS.windows, 1);
                for &position in window {
                    let Some(row_id) = row_ids.get(position as usize) else {
                        return Err(crate::core::Error::internal(
                            "side index names a position past the volume",
                        ));
                    };
                    out.push(row_id);
                }
                served += window.len() as u64;
            }
            READS.count(&READS.rows, served);
            if let Some(named) = scratch.side_ids.as_mut() {
                named.extend_from_slice(&out[out.len() - served as usize..]);
            }
            reader.release_into(&mut scratch.reader);
        }
        Ok(Some(CappedEqual::Copied))
    }

    /// Sorts the ids appended since `start` and drops the repeats
    pub(super) fn dedup_from(out: &mut Vec<i64>, start: usize) {
        out[start..].sort_unstable();
        let mut kept = start;
        for at in start..out.len() {
            if kept == start || out[at] != out[kept - 1] {
                out[kept] = out[at];
                kept += 1;
            }
        }
        out.truncate(kept);
    }
}
