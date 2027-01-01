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
/// The column an aggregate's walk over side-file candidates reads for call
/// `op`: a walk reads one column of a row group, so neither an ordered call
/// nor an expression
pub(super) fn walk_column(op: AggregateOp, input: &AggregateInput) -> Option<usize> {
    match op.order_key() {
        Some(_) => None,
        None => input.column(),
    }
}

impl SegmentedTable {
    /// The distinct values of column `col_idx` the statement sees, NULL
    /// among them when `with_null`; None when the hot rows of a column with
    /// no hot index cannot be enumerated, under a snapshot, or in a seal's overlap
    pub(super) fn distinct_column(
        &self,
        col_idx: usize,
        with_null: bool,
        deadline: Deadline,
    ) -> Result<Option<ValueSet>> {
        if self.snapshot.is_some() || self.segment_mgr.seal_overlap() > 0 {
            return Ok(None);
        }
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::volume::note_read("seg.distinct_column");
        self.newest_across_seals(|generation| {
            #[cfg(any(test, feature = "test-failpoints"))]
            crate::storage::failpoints::volume::merged_read_began();
            let schema = self.hot.schema();
            let Some(column) = schema.columns.get(col_idx) else {
                return Ok(Some(None));
            };
            let data_type = column.data_type;
            let mut distinct = ValueSet::default();
            match self.hot.get_partition_values(&column.name, deadline)? {
                Some(values) => {
                    distinct.extend(values.into_iter().filter(|v| with_null || !v.is_null()))
                }
                // Local writes leave the count blind to a row over a deleted id
                None if self.hot.has_local_changes() || self.hot.row_count(deadline)? > 0 => {
                    return Ok(Some(None))
                }
                None => {}
            }
            #[cfg(feature = "test-failpoints")]
            crate::storage::failpoints::volume::hot_and_cold_reads_split();
            let mut hot_skip: KeySet<i64> = KeySet::default();
            let (tombstones, volumes) = self.cold_view(&mut hot_skip, false)?;
            #[cfg(any(test, feature = "test-failpoints"))]
            crate::storage::failpoints::volume::merged_read_collected();
            if self.seal_moved(generation) {
                return Ok(None);
            }
            let cut = self.read_cut();
            let default = self.column_default(col_idx);
            let side = self
                .order_side_def(col_idx)
                .filter(|def| def.kind == KeyKind::OrderedI64);
            let hidden = Self::hidden_in(tombstones, hot_skip, volumes.iter().map(|(_, cs)| cs));
            for (_, cs) in volumes.iter() {
                self.volume_distinct(
                    cs,
                    side.as_ref(),
                    (col_idx, data_type, &default, with_null),
                    (&hidden, &cut),
                    &mut distinct,
                    deadline,
                )?;
            }
            self.check_cold()?;
            Ok(Some(Some(distinct)))
        })
    }

    /// Adds the values of `cs` the statement sees to `distinct`: the volume's
    /// dictionary when it hides no row, else the keys of `side` the rows
    /// shown hold, else their dictionary ids or values. A volume hidden whole is not decoded
    fn volume_distinct(
        &self,
        cs: &super::manifest::ColdSegment,
        side: Option<&SideIndexDef>,
        (col_idx, data_type, default, with_null): (usize, DataType, &Value, bool),
        (hidden, cut): (&HiddenRows, &CommitCut),
        distinct: &mut ValueSet,
        deadline: Deadline,
    ) -> Result<()> {
        let vol = &cs.volume;
        let rows = vol.meta.row_count;
        let shown = self.shown_rows(cs, hidden, cut, deadline)?;
        let positions = ShownPositions {
            bits: shown.as_deref(),
            rows,
            at: 0,
            base: 0,
            word: 0,
        };
        if positions.clone().next().is_none() {
            return Ok(());
        }
        let phys = match cs.mapping.sources.get(col_idx) {
            Some(super::writer::ColSource::Volume(phys)) => *phys,
            _ => {
                if with_null || !default.is_null() {
                    distinct.insert(default.clone());
                }
                return Ok(());
            }
        };
        if shown.is_none()
            && let Some(dictionary) = vol.get_column_dictionary(phys)?
        {
            for texts in dictionary.chunks(CHARGE_BEAT) {
                deadline.charge(DeadlineSite::StorageRead, texts.len())?;
                distinct.extend(texts.iter().map(|text| Value::Text(text.clone())));
            }
            let zone = vol.meta.zone_maps.get(phys);
            if with_null && zone.is_some_and(|zone| zone.null_count > 0) {
                distinct.insert(Value::null(data_type));
            }
            return Ok(());
        }
        if let Some(def) = side {
            let column = (phys, data_type, with_null);
            if Self::side_distinct(cs, def, shown.as_deref(), column, distinct, deadline)? {
                return Ok(());
            }
        }
        let column = vol.columns.get(phys)?;
        // Values mostly distinct in a sample go to the set whole, hashed once
        const SAMPLE: usize = 4096;
        let sample = positions.clone().take(SAMPLE);
        let (sampled, rows_sampled) =
            (column.first_of_each(sample.clone()).0.len(), sample.count());
        let dictionary = matches!(column, super::column::ColumnData::Dictionary { .. });
        let spread = !dictionary && sampled * 2 > rows_sampled;
        if deadline.is_none() {
            Self::add_values(column, positions, spread, with_null, distinct);
            return Ok(());
        }
        let mut stopped = None;
        let positions = ChargedPositions {
            positions,
            deadline,
            unpaid: 0,
            stopped: &mut stopped,
        };
        Self::add_values(column, positions, spread, with_null, distinct);
        stopped.map_or(Ok(()), Err)
    }

    /// Adds the values `column` holds at `positions` to `distinct`: every
    /// one when `spread`, else the first of each
    fn add_values(
        column: &super::column::ColumnData,
        positions: impl Iterator<Item = usize>,
        spread: bool,
        with_null: bool,
        distinct: &mut ValueSet,
    ) {
        if spread {
            for i in positions.filter(|&i| with_null || !column.is_null(i)) {
                distinct.insert(column.get_value(i));
            }
            return;
        }
        let (firsts, null) = column.first_of_each(positions);
        distinct.extend(firsts.into_iter().map(|i| column.get_value(i)));
        if let Some(i) = null.filter(|_| with_null) {
            distinct.insert(column.get_value(i));
        }
    }

    /// Adds the keys of `def`'s entry in the side file of `cs` that `shown`
    /// holds, or all, to `distinct`, NULL too when `with_null` and a shown row
    /// holds one; false, adding nothing, when the entry is not served or misses a non-null row
    fn side_distinct(
        cs: &super::manifest::ColdSegment,
        def: &SideIndexDef,
        shown: Option<&[u64]>,
        (phys, data_type, with_null): (usize, DataType, bool),
        distinct: &mut ValueSet,
        deadline: Deadline,
    ) -> Result<bool> {
        use super::secondary::{is_refused, READS};
        let mut stopped = None;
        let mut paid = |units: usize| match deadline.charge(DeadlineSite::StorageRead, units) {
            Ok(()) => true,
            Err(error) => {
                stopped = Some(error);
                false
            }
        };
        let Some(side) = cs.side_for(def, Capability::Range) else {
            return Ok(false);
        };
        let (Some(entry), Some(zone)) = (
            side.directory().entry(def.identity),
            cs.volume.meta.zone_maps.get(phys),
        ) else {
            return Ok(false);
        };
        // A NaN has no key
        if entry.n_positions + zone.null_count as u64 != cs.volume.meta.row_count as u64 {
            return Ok(false);
        }
        let reader = match side.reader(def.identity, 1) {
            Ok(reader) => reader,
            Err(error) if is_refused(&error) => {
                READS.count(&READS.refused, 1);
                return Ok(false);
            }
            Err(error) => return Err(side_error(error)),
        };
        let value: fn(i64) -> Value = match def.components.first().map(|c| c.domain) {
            Some(Domain::Integer) => Value::Integer,
            Some(Domain::Float) => |key| Value::Float(super::side_index::float_of_key(key)),
            Some(Domain::Timestamp) => super::writer::timestamp_value,
            _ => return Ok(false),
        };
        let null = match shown {
            None => {
                distinct.reserve(entry.n_keys as usize);
                reader
                    .each_key_page(|keys| {
                        let more = paid(keys.len());
                        if more {
                            distinct.extend(keys.iter().map(|&key| value(key)));
                        }
                        more
                    })
                    .map_err(side_error)?;
                zone.null_count > 0
            }
            Some(bits) => {
                let rows = shown_count(bits, cs.volume.meta.row_count);
                let shown = |p: u32| {
                    bits.get(p as usize >> 6)
                        .is_some_and(|w| w >> (p & 63) & 1 != 0)
                };
                distinct.reserve(rows.min(entry.n_keys) as usize);
                // A refusal comes before any key, so the scan still answers
                let keyed = match reader.each_shown_key(
                    shown,
                    |key| {
                        distinct.insert(value(key));
                    },
                    |positions| paid(positions as usize),
                ) {
                    Ok(keyed) => keyed,
                    Err(error) if is_refused(&error) => {
                        READS.count(&READS.refused, 1);
                        return Ok(false);
                    }
                    Err(error) => return Err(side_error(error)),
                };
                // Shown rows past the shown keyed positions hold NULL
                zone.null_count > 0 && rows > keyed
            }
        };
        if let Some(error) = stopped {
            return Err(error);
        }
        if with_null && null {
            distinct.insert(Value::null(data_type));
        }
        Ok(true)
    }

    /// Groups of `index` in key order, up to `max_rows` rows and `max_bytes`
    /// of keys and ids. A group that does not fit is left out whole, so what
    /// comes back is a prefix of the index. None when the index is closed.
    pub(super) fn capture_groups(
        index: &dyn Index,
        max_rows: usize,
        max_bytes: usize,
    ) -> Result<Option<CapturedGroups>> {
        let mut keys: Vec<Value> = Vec::new();
        let mut ids: Vec<i64> = Vec::new();
        let mut ranges: Vec<(usize, usize)> = Vec::new();
        let mut bytes = 0usize;
        let mut full = false;
        let walked = index.for_each_group(&mut |key: &Value, row_ids: GroupIds<'_>| {
            // Sized before anything is copied: a group that does not fit
            // leaves the capture whole
            let cost = Self::capture_cost(key, row_ids.len());
            if ids.len() + row_ids.len() > max_rows || bytes + cost > max_bytes {
                full = true;
                return Ok(false);
            }
            let start = ids.len();
            for page in row_ids.pages() {
                ids.extend_from_slice(page);
            }
            ranges.push((start, ids.len()));
            keys.push(key.clone());
            bytes += cost;
            Ok(true)
        });
        match walked {
            Some(Ok(())) => {}
            Some(Err(e)) => return Err(e),
            None => return Ok(None),
        }
        let mut capture = CapturedGroups::new(keys, ids, ranges);
        if !full {
            capture.mark_complete();
        }
        Ok(Some(capture))
    }

    /// What a group costs the capture: its key, and eight bytes per row id.
    fn capture_cost(key: &Value, rows: usize) -> usize {
        let key_bytes = match key {
            Value::Text(text) => text.len(),
            _ => std::mem::size_of::<Value>(),
        };
        key_bytes + rows * std::mem::size_of::<i64>()
    }

    /// Generic fallback for min_column scan on non-numeric column types.
    /// Used for Dictionary, Boolean, and Bytes columns where typed direct
    /// comparison is not practical.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn min_column_scan_generic(
        &self,
        row_ids: &RowIds,
        shown: &ShownRows,
        col: &super::column::ColumnData,
        overall_min: &mut Option<Value>,
        deadline: Deadline,
    ) -> Result<()> {
        for rows in row_groups(0..row_ids.len()) {
            deadline.charge(DeadlineSite::StorageAggregate, rows.len())?;
            for i in rows {
                if col.is_null(i) || !shown.has(i) {
                    continue;
                }
                let val = col.get_value(i);
                match overall_min {
                    None => *overall_min = Some(val),
                    &mut Some(ref current) => {
                        if let Ok(std::cmp::Ordering::Less) = val.compare(current) {
                            *overall_min = Some(val);
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Generic fallback for max_column scan on non-numeric column types.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn max_column_scan_generic(
        &self,
        row_ids: &RowIds,
        shown: &ShownRows,
        col: &super::column::ColumnData,
        overall_max: &mut Option<Value>,
        deadline: Deadline,
    ) -> Result<()> {
        for rows in row_groups(0..row_ids.len()) {
            deadline.charge(DeadlineSite::StorageAggregate, rows.len())?;
            for i in rows {
                if col.is_null(i) || !shown.has(i) {
                    continue;
                }
                let val = col.get_value(i);
                match overall_max {
                    None => *overall_max = Some(val),
                    &mut Some(ref current) => {
                        if let Ok(std::cmp::Ordering::Greater) = val.compare(current) {
                            *overall_max = Some(val);
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

/// The group column of an aggregation the volumes answer, by its place in
/// the table: text read by its dictionary ids, INTEGER or TIMESTAMP by its
/// integers, a TIMESTAMP's bucket by its integers' buckets; none for the one
/// group of an aggregation without GROUP BY, `Many` for several keys, read
/// together as one
#[derive(Clone, Copy)]
pub(super) enum GroupColumn {
    None,
    Text(usize),
    Integer(usize),
    Bucket(usize, crate::functions::scalar::TimeBucket),
    Many,
}

/// How one volume's rows find their group, each key's group cached once found
pub(super) trait GroupOf {
    /// The group of row `i` in `part`; None for a new key past its group cap
    fn group(&mut self, part: &mut GroupedAggregates, i: usize) -> Option<usize>;

    /// Whether a computed key failed on a row, which the statement's own
    /// path reads to raise its error
    fn failed(&self) -> bool {
        false
    }
}

/// The one group, of no key or of a value the volume holds for every row
pub(super) struct FixedGroup<'v>(pub(super) Option<&'v Value>, pub(super) Option<usize>);

impl GroupOf for FixedGroup<'_> {
    #[inline(always)]
    fn group(&mut self, part: &mut GroupedAggregates, _: usize) -> Option<usize> {
        if self.1.is_none() {
            self.1 = part.group(self.0.map_or(&[] as &[Value], std::slice::from_ref));
        }
        self.1
    }
}

/// A text group column, read by its dictionary ids
pub(super) struct TextGroups<'v> {
    pub(super) ids: &'v [u32],
    pub(super) dictionary: &'v [crate::common::SmartString],
    pub(super) nulls: &'v [bool],
    /// Each entry's group, NULL's last, `u32::MAX` while it has none
    pub(super) known: Vec<u32>,
}

impl GroupOf for TextGroups<'_> {
    #[inline(always)]
    fn group(&mut self, part: &mut GroupedAggregates, i: usize) -> Option<usize> {
        let slot = match self.nulls[i] {
            true => self.dictionary.len(),
            false => self.ids[i] as usize,
        };
        if self.known[slot] == u32::MAX {
            let key = match self.dictionary.get(slot) {
                Some(text) => Value::Text(text.clone()),
                None => Value::Null(DataType::Text),
            };
            self.known[slot] = part.group(std::slice::from_ref(&key))? as u32;
        }
        Some(self.known[slot] as usize)
    }
}

/// An INTEGER or TIMESTAMP group column, read by its integers
pub(super) struct IntegerGroups<'v> {
    pub(super) column: &'v super::column::ColumnData,
    pub(super) known: KeyMap<i64, u32>,
    pub(super) null: Option<u32>,
}

impl GroupOf for IntegerGroups<'_> {
    #[inline(always)]
    fn group(&mut self, part: &mut GroupedAggregates, i: usize) -> Option<usize> {
        let is_null = self.column.is_null(i);
        let found = match is_null {
            true => self.null,
            false => self.known.get(&self.column.get_i64(i)).copied(),
        };
        if let Some(group) = found {
            return Some(group as usize);
        }
        let key = self.column.get_value(i);
        let group = part.group(std::slice::from_ref(&key))? as u32;
        match is_null {
            true => self.null = Some(group),
            false => {
                self.known.insert(self.column.get_i64(i), group);
            }
        }
        Some(group as usize)
    }
}

/// A TIMESTAMP column's buckets as runs of nanoseconds, each found once and
/// held with its id; the last run is checked first, and a row inside it
/// finds its id with no truncation
struct BucketSpans {
    bucket: crate::functions::scalar::TimeBucket,
    /// The last run's first and last nanosecond and its id; empty at first
    last: (i64, i64, u32),
    spans: KeyMap<chrono::DateTime<chrono::Utc>, (i64, i64, u32)>,
}

impl BucketSpans {
    fn new(bucket: crate::functions::scalar::TimeBucket) -> Self {
        Self {
            bucket,
            last: (1, 0, 0),
            spans: KeyMap::default(),
        }
    }

    /// The id of the bucket of `at`; a new bucket takes the id `new_id`
    /// gives its start and the count of buckets held, None for none
    #[inline(always)]
    fn id(
        &mut self,
        at: i64,
        new_id: impl FnOnce(chrono::DateTime<chrono::Utc>, usize) -> Option<u32>,
    ) -> Option<u32> {
        let (lo, hi, id) = self.last;
        match lo <= at && at <= hi {
            true => Some(id),
            false => self.find(at, new_id),
        }
    }

    /// `id` for a timestamp outside the last run
    #[cold]
    #[inline(never)]
    fn find(
        &mut self,
        at: i64,
        new_id: impl FnOnce(chrono::DateTime<chrono::Utc>, usize) -> Option<u32>,
    ) -> Option<u32> {
        let start = self.bucket.truncate_nanos(at);
        let span = match self.spans.get(&start) {
            Some(&span) => span,
            None => {
                let (lo, hi) = self.bucket.span_nanos(at);
                let span = (lo, hi, new_id(start, self.spans.len())?);
                self.spans.insert(start, span);
                span
            }
        };
        self.last = span;
        Some(span.2)
    }
}

/// A TIMESTAMP group column's buckets, each bucket's group held by its run
pub(super) struct BucketGroups<'v> {
    column: &'v super::column::ColumnData,
    spans: BucketSpans,
    null: Option<u32>,
}

impl<'v> BucketGroups<'v> {
    pub(super) fn new(
        column: &'v super::column::ColumnData,
        bucket: crate::functions::scalar::TimeBucket,
    ) -> Self {
        Self {
            column,
            spans: BucketSpans::new(bucket),
            null: None,
        }
    }
}

impl GroupOf for BucketGroups<'_> {
    #[inline(always)]
    fn group(&mut self, part: &mut GroupedAggregates, i: usize) -> Option<usize> {
        if self.column.is_null(i) {
            if self.null.is_none() {
                let key = Value::null_unknown();
                self.null = Some(part.group(std::slice::from_ref(&key))? as u32);
            }
            return self.null.map(|group| group as usize);
        }
        let group = self.spans.id(self.column.get_i64(i), |start, _| {
            let key = Value::Timestamp(start);
            part.group(std::slice::from_ref(&key))
                .map(|group| group as u32)
        })?;
        Some(group as usize)
    }
}

/// Mixed-radix keys up to this many are held in an array, larger ones in a map
const DENSE_KEYS: u64 = 1 << 16;

/// One of several group columns, each row read as a slot below its radix
enum KeySlots<'v> {
    /// Dictionary ids, NULL's slot last
    Text {
        ids: &'v [u32],
        dictionary: &'v [crate::common::SmartString],
        nulls: &'v [bool],
    },
    /// Integers, slots handed out as values first come, NULL's slot 0
    Integer {
        column: &'v super::column::ColumnData,
        slots: KeyMap<i64, u32>,
    },
    /// A TIMESTAMP column's buckets, slots handed out as buckets first come,
    /// NULL's slot 0
    Bucket {
        column: &'v super::column::ColumnData,
        spans: BucketSpans,
    },
    /// A value the volume holds for every row, bucketed when its key is
    Fixed(Value),
}

impl KeySlots<'_> {
    #[inline(always)]
    fn slot(&mut self, i: usize) -> u64 {
        match self {
            Self::Text {
                ids,
                dictionary,
                nulls,
            } => match nulls[i] {
                true => dictionary.len() as u64,
                false => ids[i] as u64,
            },
            Self::Integer { column, slots } => match column.is_null(i) {
                true => 0,
                false => {
                    let next = slots.len() as u32 + 1;
                    *slots.entry(column.get_i64(i)).or_insert(next) as u64
                }
            },
            Self::Bucket { column, spans } => match column.is_null(i) {
                true => 0,
                // A slot is always handed out, so the id is never None
                false => spans
                    .id(column.get_i64(i), |_, held| Some(held as u32 + 1))
                    .map_or(0, u64::from),
            },
            Self::Fixed(_) => 0,
        }
    }

    /// The value of row `i`, for its group's key
    fn value(&self, i: usize) -> Value {
        match self {
            Self::Text {
                ids,
                dictionary,
                nulls,
            } => match nulls[i] {
                true => Value::Null(DataType::Text),
                false => Value::Text(dictionary[ids[i] as usize].clone()),
            },
            Self::Integer { column, .. } => column.get_value(i),
            Self::Bucket { column, spans } => match column.is_null(i) {
                true => Value::null_unknown(),
                false => Value::Timestamp(spans.bucket.truncate_nanos(column.get_i64(i))),
            },
            Self::Fixed(value) => value.clone(),
        }
    }
}

/// Several group columns, each row's slots read as one mixed-radix key;
/// a key's group is held in an array for a small key space, else a map
pub(super) struct ManyGroups<'v> {
    columns: smallvec::SmallVec<[(KeySlots<'v>, u64); 4]>,
    /// The computed keys, each by its place in `columns`, with the run of
    /// their programs, and whether one failed, which declines the volume
    computed: smallvec::SmallVec<[(usize, &'v GroupBy); 1]>,
    run: ArgumentRun,
    failed: bool,
    /// The groups made, whether each row's key is computed, not held, and
    /// then the last row's key and group
    made: usize,
    per_row: bool,
    last: Option<(smallvec::SmallVec<[Value; 4]>, usize)>,
    /// Each key's group, `u32::MAX` while it has none; empty when sparse
    dense: Vec<u32>,
    sparse: KeyMap<u64, u32>,
}

impl<'v> ManyGroups<'v> {
    /// The key of `group_by` in `vol`; None when a column is missing, a text
    /// one is not a dictionary, a bucket rejects a value the volume holds
    /// for every row, or the key space passes `u64`
    pub(super) fn of(
        vol: &'v FrozenVolume,
        mapping: &'v super::writer::ColumnMapping,
        schema: &crate::core::Schema,
        group_by: &'v [GroupBy],
    ) -> std::io::Result<Option<Self>> {
        use super::writer::ColSource;
        // Each column's radix from the volume's metadata, before a column
        // is read: a key space past `u64` declines with nothing decoded
        let mut radices = smallvec::SmallVec::<[u64; 4]>::new();
        let mut keys: u64 = 1;
        for &GroupBy { column: at, .. } in group_by {
            let radix = match (mapping.sources.get(at), schema.columns[at].data_type) {
                (Some(ColSource::Default(_)), _) => 1,
                (Some(ColSource::Volume(phys)), DataType::Text) => {
                    match vol.columns.get_column_dictionary(*phys)? {
                        Some(dictionary) => dictionary.len() as u64 + 1,
                        None => return Ok(None),
                    }
                }
                (Some(ColSource::Volume(_)), _) => vol.meta.row_count as u64 + 1,
                (None, _) => return Ok(None),
            };
            let Some(more) = keys.checked_mul(radix) else {
                return Ok(None);
            };
            radices.push(radix);
            keys = more;
        }
        let mut columns = smallvec::SmallVec::new();
        let mut stride: u64 = 1;
        let mut computed = smallvec::SmallVec::new();
        for (key, radix) in group_by.iter().zip(radices) {
            let (at, bucket) = (key.column, key.bucket);
            // A bucket of words that are no nanoseconds is computed from the
            // time each value reads as, where the statement gave the bucket
            // the program a computed key has
            let far = |phys: &usize| bucket.is_some() && !vol.meta.words_are_nanos(*phys);
            let far = matches!(mapping.sources.get(at), Some(ColSource::Volume(phys)) if far(phys));
            match (&key.program, bucket) {
                (None, _) if far => return Ok(None),
                (Some(_), None) => computed.push((columns.len(), key)),
                (Some(_), Some(_)) if far => computed.push((columns.len(), key)),
                _ => {}
            }
            let slots = match (mapping.sources.get(at), bucket.filter(|_| !far)) {
                (Some(ColSource::Default(value)), None) => KeySlots::Fixed(value.clone()),
                (Some(ColSource::Default(value)), Some(bucket)) => {
                    match GroupBy::bucketed(bucket, value) {
                        Some(value) => KeySlots::Fixed(value),
                        None => return Ok(None),
                    }
                }
                (Some(ColSource::Volume(phys)), Some(bucket)) => KeySlots::Bucket {
                    column: vol.columns.get(*phys)?,
                    spans: BucketSpans::new(bucket),
                },
                (Some(ColSource::Volume(phys)), None) => {
                    match (schema.columns[at].data_type, vol.columns.get(*phys)?) {
                        (
                            DataType::Text,
                            super::column::ColumnData::Dictionary {
                                ids,
                                dictionary,
                                nulls,
                            },
                        ) => KeySlots::Text {
                            ids,
                            dictionary,
                            nulls,
                        },
                        (DataType::Text, _) => return Ok(None),
                        (_, column) => KeySlots::Integer {
                            column,
                            slots: KeyMap::default(),
                        },
                    }
                }
                (None, _) => return Ok(None),
            };
            columns.push((slots, stride));
            stride *= radix;
        }
        let dense = match keys <= DENSE_KEYS {
            true => vec![u32::MAX; keys as usize],
            false => Vec::new(),
        };
        Ok(Some(Self {
            columns,
            computed,
            run: ArgumentRun::default(),
            failed: false,
            made: 0,
            per_row: false,
            last: None,
            dense,
            sparse: KeyMap::default(),
        }))
    }

    /// `group` for a key not seen yet in this volume: a computed key's
    /// program runs here, once per value of its column, on a row that is
    /// shown and passes the WHERE
    #[cold]
    #[inline(never)]
    fn first(&mut self, part: &mut GroupedAggregates, i: usize, key: u64) -> Option<usize> {
        let group = self.keyed(part, i)?;
        match self.dense.get_mut(key as usize) {
            Some(held) => *held = group as u32,
            None => {
                self.sparse.insert(key, group as u32);
            }
        }
        // Values that each make no group of their own key each row once
        // so many are held that holding them costs more than computing
        self.made = self.made.max(group + 1);
        if !self.computed.is_empty() && self.sparse.len() >= HELD_VALUES {
            self.per_row = self.sparse.len() > 4 * self.made;
            if self.per_row {
                self.sparse = KeyMap::default();
            }
        }
        Some(group)
    }

    /// Row `i`'s key, its computed keys computed; None when one is not
    /// taken, as `GroupBy::computed` says
    fn key_values(&mut self, i: usize) -> Option<smallvec::SmallVec<[Value; 4]>> {
        let mut values: smallvec::SmallVec<[Value; 4]> = self
            .columns
            .iter()
            .map(|(slots, _)| slots.value(i))
            .collect();
        for &(at, key) in &self.computed {
            match key.key_of(&values[at], &mut self.run) {
                Some(value) => values[at] = value,
                None => {
                    self.failed = true;
                    return None;
                }
            }
        }
        Some(values)
    }

    /// The group of row `i`'s key
    fn keyed(&mut self, part: &mut GroupedAggregates, i: usize) -> Option<usize> {
        let values = self.key_values(i)?;
        part.group(values.as_slice())
    }

    /// `keyed` for a row whose key is not held: a row whose key is the
    /// last row's, as a run of rows' keys often are, takes its group
    fn keyed_row(&mut self, part: &mut GroupedAggregates, i: usize) -> Option<usize> {
        if let ([(slots, _)], &[(_, key)]) = (&self.columns[..], &self.computed[..]) {
            let Some(value) = key.key_of(&slots.value(i), &mut self.run) else {
                self.failed = true;
                return None;
            };
            if let Some((last, group)) = &self.last
                && last[0] == value
            {
                return Some(*group);
            }
            let group = part.group(std::slice::from_ref(&value))?;
            self.last = Some((smallvec::smallvec![value], group));
            return Some(group);
        }
        let values = self.key_values(i)?;
        if let Some((last, group)) = &self.last
            && *last == values
        {
            return Some(*group);
        }
        let group = part.group(values.as_slice())?;
        self.last = Some((values, group));
        Some(group)
    }
}

/// Values of a computed key's columns a volume holds the groups of before
/// it judges whether to key each row instead
const HELD_VALUES: usize = 1 << 16;

impl GroupOf for ManyGroups<'_> {
    #[inline(always)]
    fn group(&mut self, part: &mut GroupedAggregates, i: usize) -> Option<usize> {
        if self.per_row {
            return self.keyed_row(part, i);
        }
        let mut key = 0;
        for (slots, stride) in self.columns.iter_mut() {
            key += slots.slot(i) * *stride;
        }
        let held = match self.dense.is_empty() {
            false => Some(self.dense[key as usize]).filter(|&g| g != u32::MAX),
            true => self.sparse.get(&key).copied(),
        };
        match held {
            Some(group) => Some(group as usize),
            None => self.first(part, i, key),
        }
    }

    fn failed(&self) -> bool {
        self.failed
    }
}

/// How one aggregate call reads a volume's rows: COUNT reads only whether
/// the value is NULL, the others read the value
pub(super) enum ColdInput<'a> {
    Star,
    Present(&'a super::column::ColumnData),
    Integer(&'a [i64], &'a [bool]),
    Float(&'a [f64], &'a [bool]),
    /// A column read as values, with the ORDER BY key's column of a FIRST
    /// or LAST
    Value(
        &'a super::column::ColumnData,
        Option<&'a super::column::ColumnData>,
    ),
    Default(Value),
}

/// What COUNT is fed for a row it counts
static COUNTED: Value = Value::Boolean(true);

impl<'a> ColdInput<'a> {
    /// How call `op` reads `col`, a volume's column or one of its row groups
    pub(super) fn of(op: AggregateOp, col: &'a super::column::ColumnData) -> Self {
        use super::column::ColumnData;
        match (op, col) {
            (AggregateOp::CountStar, _) => ColdInput::Star,
            (AggregateOp::Count, _) => ColdInput::Present(col),
            (_, ColumnData::Int64 { values, nulls }) => ColdInput::Integer(values, nulls),
            (_, ColumnData::Float64 { values, nulls }) => ColdInput::Float(values, nulls),
            _ => ColdInput::Value(col, None),
        }
    }

    /// How call `op` of the column at `col_idx` reads `vol`; None when its
    /// layout lacks the column
    fn resolve(
        vol: &'a FrozenVolume,
        mapping: &super::writer::ColumnMapping,
        op: AggregateOp,
        col_idx: usize,
    ) -> Result<Option<ColdInput<'a>>> {
        if op == AggregateOp::CountStar {
            return Ok(Some(ColdInput::Star));
        }
        let Some(source) = mapping.sources.get(col_idx) else {
            return Ok(None);
        };
        // A key or value the volume does not hold is the scan's to read
        if let Some(key) = op.order_key() {
            use super::writer::ColSource::Volume;
            return match (source, mapping.sources.get(key)) {
                (Volume(value), Some(Volume(key))) => Ok(Some(ColdInput::Value(
                    vol.columns.get(*value)?,
                    Some(vol.columns.get(*key)?),
                ))),
                _ => Ok(None),
            };
        }
        Ok(Some(match source {
            super::writer::ColSource::Volume(phys_idx) => {
                ColdInput::of(op, vol.columns.get(*phys_idx)?)
            }
            super::writer::ColSource::Default(val) => ColdInput::Default(val.clone()),
        }))
    }
}

/// The inputs of one volume's calls, and how a row of it feeds them: plain
/// columns, or with expressions beside them, which only a statement holding
/// one builds, so the column calls' loop keeps its shape
pub(super) trait VolumeInputs<'v>: Sized {
    /// The inputs of `aggregates` in `vol`; None when its layout lacks one
    fn resolve(
        vol: &'v FrozenVolume,
        mapping: &super::writer::ColumnMapping,
        aggregates: &[AggregateCall],
    ) -> Result<Option<Self>>;

    /// Feeds row `i` to the calls of `group` in `part`, or holds it for
    /// them, keeping the first error a row raises
    fn feed_in(&mut self, part: &mut GroupedAggregates, group: usize, i: usize);

    /// Feeds the rows still held, once a run of rows ends
    fn finish(&mut self, part: &mut GroupedAggregates);

    /// The first error a row raised, taken
    fn take_error(&mut self) -> Option<crate::core::Error>;

    /// Whether a row raised an error, which ends the rows
    fn stopped(&self) -> bool;
}

impl<'v> VolumeInputs<'v> for Vec<ColdInput<'v>> {
    fn resolve(
        vol: &'v FrozenVolume,
        mapping: &super::writer::ColumnMapping,
        aggregates: &[AggregateCall],
    ) -> Result<Option<Self>> {
        let mut inputs = Vec::with_capacity(aggregates.len());
        for (op, input) in aggregates {
            let Some(col_idx) = input.column() else {
                return Ok(None);
            };
            match ColdInput::resolve(vol, mapping, *op, col_idx)? {
                Some(input) => inputs.push(input),
                None => return Ok(None),
            }
        }
        Ok(Some(inputs))
    }

    #[inline(always)]
    fn feed_in(&mut self, part: &mut GroupedAggregates, group: usize, i: usize) {
        accumulate_columnar(part.aggregates(group), self, i);
    }

    #[inline(always)]
    fn finish(&mut self, _: &mut GroupedAggregates) {}

    #[inline(always)]
    fn take_error(&mut self) -> Option<crate::core::Error> {
        None
    }

    #[inline(always)]
    fn stopped(&self) -> bool {
        false
    }
}

/// The inputs of a volume's calls when one of them reads an expression, the
/// first error a row's expression raised, and the run expressions take
pub(super) struct RichInputs<'a> {
    /// The column calls, each with its place among the calls
    plain: Vec<(usize, ColdInput<'a>)>,
    /// Each expression's cells, in the order the batch holds them
    cells: Vec<Vec<ProgramCell<'a>>>,
    batch: ExpressionBatch,
    failed: Option<crate::core::Error>,
}

/// A column an expression reads in a volume, or the value the volume holds
/// for every row
enum ProgramCell<'a> {
    Column(&'a super::column::ColumnData),
    Fixed(Value),
}

impl ProgramCell<'_> {
    /// The cells of the rows at `positions`, onto `leaf`
    fn gather(&self, positions: &[usize], leaf: &mut Vec<Value>) {
        use super::column::ColumnData;
        match self {
            ProgramCell::Column(ColumnData::Int64 { values, nulls }) => {
                leaf.extend(positions.iter().map(|&i| match nulls[i] {
                    true => Value::Null(DataType::Integer),
                    false => Value::Integer(values[i]),
                }))
            }
            ProgramCell::Column(ColumnData::Float64 { values, nulls }) => {
                leaf.extend(positions.iter().map(|&i| match nulls[i] {
                    true => Value::Null(DataType::Float),
                    false => Value::Float(values[i]),
                }))
            }
            ProgramCell::Column(data) => leaf.extend(positions.iter().map(|&i| data.get_value(i))),
            ProgramCell::Fixed(value) => leaf.extend(positions.iter().map(|_| value.clone())),
        }
    }
}

impl RichInputs<'_> {
    /// Feeds the held rows, keeping the first error
    fn flush(&mut self, part: &mut GroupedAggregates) {
        let cells = &self.cells;
        let gather = |a: usize, k: usize, positions: &[usize], leaf: &mut Vec<Value>| {
            cells[a][k].gather(positions, leaf)
        };
        if let Err(error) = self.batch.flush(part, gather) {
            self.failed.get_or_insert(error);
        }
    }
}

impl<'v> VolumeInputs<'v> for RichInputs<'v> {
    fn resolve(
        vol: &'v FrozenVolume,
        mapping: &super::writer::ColumnMapping,
        aggregates: &[AggregateCall],
    ) -> Result<Option<Self>> {
        let mut plain = Vec::with_capacity(aggregates.len());
        let mut cells = Vec::new();
        let mut programs = Vec::new();
        for (at, (op, input)) in aggregates.iter().enumerate() {
            match input {
                AggregateInput::Column(col_idx) => {
                    match ColdInput::resolve(vol, mapping, *op, *col_idx)? {
                        Some(input) => plain.push((at, input)),
                        None => return Ok(None),
                    }
                }
                AggregateInput::Program(program) => match program_cells(vol, mapping, program)? {
                    Some(held) => {
                        cells.push(held);
                        programs.push((at, Arc::clone(program)));
                    }
                    None => return Ok(None),
                },
            }
        }
        Ok(Some(RichInputs {
            plain,
            cells,
            batch: ExpressionBatch::new(programs.into_iter()),
            failed: None,
        }))
    }

    #[inline(always)]
    fn feed_in(&mut self, part: &mut GroupedAggregates, group: usize, i: usize) {
        let runs = part.aggregates(group);
        for (at, input) in &self.plain {
            accumulate_columnar(
                std::slice::from_mut(&mut runs[*at]),
                std::slice::from_ref(input),
                i,
            );
        }
        if self.batch.hold_position(group, i) {
            self.flush(part);
        }
    }

    fn finish(&mut self, part: &mut GroupedAggregates) {
        self.flush(part);
    }

    fn take_error(&mut self) -> Option<crate::core::Error> {
        self.failed.take()
    }

    #[inline(always)]
    fn stopped(&self) -> bool {
        self.failed.is_some()
    }
}

/// The cells of `program`'s columns in `vol`; None when its layout lacks
/// one of them
fn program_cells<'v>(
    vol: &'v FrozenVolume,
    mapping: &super::writer::ColumnMapping,
    program: &ArgumentProgram,
) -> Result<Option<Vec<ProgramCell<'v>>>> {
    let mut cells = Vec::with_capacity(program.columns.len());
    for &column in &program.columns {
        cells.push(match mapping.sources.get(column) {
            Some(super::writer::ColSource::Volume(phys)) => {
                ProgramCell::Column(vol.columns.get(*phys)?)
            }
            Some(super::writer::ColSource::Default(value)) => ProgramCell::Fixed(value.clone()),
            None => return Ok(None),
        });
    }
    Ok(Some(cells))
}

/// `rows` cut into runs of at most a row group each
pub(super) fn row_groups(
    rows: std::ops::Range<usize>,
) -> impl Iterator<Item = std::ops::Range<usize>> {
    let end = rows.end;
    rows.step_by(super::column::ROW_GROUP_SIZE)
        .map(move |from| from..(from + super::column::ROW_GROUP_SIZE).min(end))
}

/// The positions of a volume a read shows, from `shown_rows`; every one
/// when None
pub(super) struct ShownRows(pub(super) Option<Vec<u64>>);

impl ShownRows {
    #[inline(always)]
    pub(super) fn has(&self, pos: usize) -> bool {
        self.0
            .as_ref()
            .is_none_or(|bits| (bits[pos >> 6] >> (pos & 63)) & 1 == 1)
    }
}

/// Feeds row `i` of `value` and `key` to a FIRST or LAST run, out of line
/// so the other calls' loop keeps its shape
#[cold]
#[inline(never)]
fn accumulate_ordered(
    run: &mut CompiledAggregate,
    value: &super::column::ColumnData,
    key: &super::column::ColumnData,
    i: usize,
) {
    if !value.is_null(i) {
        run.accumulate_ordered(&value.get_value(i), &key.get_value(i));
    }
}

/// Feeds row `i` of a volume to the runs of every call
#[inline(always)]
pub(super) fn accumulate_columnar(
    runs: &mut [CompiledAggregate],
    inputs: &[ColdInput<'_>],
    i: usize,
) {
    for (run, input) in runs.iter_mut().zip(inputs) {
        match input {
            ColdInput::Star => run.accumulate(&COUNTED),
            ColdInput::Present(col) => {
                if !col.is_null(i) {
                    run.accumulate(&COUNTED);
                }
            }
            ColdInput::Integer(values, nulls) => {
                if !nulls[i] {
                    run.accumulate(&Value::Integer(values[i]));
                }
            }
            ColdInput::Float(values, nulls) => {
                if !nulls[i] {
                    run.accumulate(&Value::Float(values[i]));
                }
            }
            ColdInput::Value(col, None) => run.accumulate(&col.get_value(i)),
            ColdInput::Value(col, Some(key)) => accumulate_ordered(run, col, key, i),
            ColdInput::Default(value) => run.accumulate(value),
        }
    }
}

/// Each call's run over every row of a volume, from its statistics; None
/// when they do not give one of them what the rows, added in order, would
pub(super) fn runs_from_stats(
    vol: &FrozenVolume,
    mapping: &super::writer::ColumnMapping,
    aggregates: &[AggregateCall],
) -> Option<smallvec::SmallVec<[CompiledAggregate; 4]>> {
    let meta = &vol.meta;
    let rows = meta.row_count as i64;
    let run = |(op, input): &AggregateCall| {
        if *op == AggregateOp::CountStar {
            return Some(CompiledAggregate::CountStar { count: rows });
        }
        let super::writer::ColSource::Volume(col) = *mapping.sources.get(input.column()?)? else {
            return None;
        };
        let nulls = i64::from(meta.zone_maps.get(col)?.null_count);
        if *op == AggregateOp::Count {
            return Some(CompiledAggregate::Count {
                count: rows - nulls,
            });
        }
        // The loop keeps a NaN's own bits, and a V4 file's statistics or the
        // bounds of a time column in the older form are not trusted
        if !meta.bounds_of_cells
            || meta.nan_count(col) != Some(0)
            || meta.legacy_timestamps.contains(&col)
        {
            return None;
        }
        match op {
            AggregateOp::Sum | AggregateOp::Avg => {
                // FLOAT sums merge by their values' sizes, which statistics only bound
                if *meta.column_types.get(col)? != DataType::Integer {
                    return None;
                }
                let mut state = SumAccumulator::default();
                meta.add_stats_sum(col, false, &mut state)
                    .then_some(match op {
                        AggregateOp::Sum => CompiledAggregate::Sum { state },
                        _ => CompiledAggregate::Avg { state },
                    })
            }
            AggregateOp::Min => Some(CompiledAggregate::Min {
                min_value: meta.stats_min(col)?.cloned(),
            }),
            AggregateOp::Max => Some(CompiledAggregate::Max {
                max_value: meta.stats_max(col)?.cloned(),
            }),
            _ => None,
        }
    };
    aggregates.iter().map(run).collect()
}

/// Whether the filtered and grouped storage aggregates take every call:
/// SUM and AVG over numbers, MIN and MAX over numbers and timestamps, FIRST
/// and LAST of a number, timestamp or boolean by one of those, read from a
/// volume's column without a text value per row; any other call leaves the
/// query to the general path
pub(super) fn typed_aggregates_answer(schema: &Schema, aggregates: &[AggregateCall]) -> bool {
    aggregates.iter().all(|(op, input)| {
        let col_idx = match input {
            AggregateInput::Column(column) => *column,
            // An expression's value feeds its call as the statement's own
            // path feeds it, whatever its type
            AggregateInput::Program(_) => return op.order_key().is_none(),
        };
        let op = *op;
        let data_type = schema.columns.get(col_idx).map(|c| c.data_type);
        match op {
            AggregateOp::CountStar | AggregateOp::Count => true,
            AggregateOp::Sum | AggregateOp::Avg => matches!(
                data_type,
                Some(DataType::Integer | DataType::Float | DataType::Boolean)
            ),
            AggregateOp::Min | AggregateOp::Max => matches!(
                data_type,
                Some(DataType::Integer | DataType::Float | DataType::Timestamp)
            ),
            AggregateOp::First { key, .. } | AggregateOp::Last { key, .. } => {
                matches!(
                    data_type,
                    Some(
                        DataType::Integer
                            | DataType::Float
                            | DataType::Timestamp
                            | DataType::Boolean
                    )
                ) && matches!(
                    schema.columns.get(key).map(|c| c.data_type),
                    Some(DataType::Integer | DataType::Float | DataType::Timestamp)
                )
            }
        }
    })
}

pub(super) fn compare_i64(lhs: i64, rhs: i64, op: crate::core::Operator) -> bool {
    match op {
        crate::core::Operator::Eq => lhs == rhs,
        crate::core::Operator::Ne => lhs != rhs,
        crate::core::Operator::Gt => lhs > rhs,
        crate::core::Operator::Gte => lhs >= rhs,
        crate::core::Operator::Lt => lhs < rhs,
        crate::core::Operator::Lte => lhs <= rhs,
        _ => false,
    }
}

/// Compare two f64 values using the given operator.
#[inline(always)]
pub(super) fn compare_f64(lhs: f64, rhs: f64, op: crate::core::Operator) -> bool {
    use crate::core::value::{f64_eq, f64_ge, f64_gt, f64_le, f64_lt, f64_ne};
    match op {
        crate::core::Operator::Eq => f64_eq(lhs, rhs),
        crate::core::Operator::Ne => f64_ne(lhs, rhs),
        crate::core::Operator::Gt => f64_gt(lhs, rhs),
        crate::core::Operator::Gte => f64_ge(lhs, rhs),
        crate::core::Operator::Lt => f64_lt(lhs, rhs),
        crate::core::Operator::Lte => f64_le(lhs, rhs),
        _ => false,
    }
}
