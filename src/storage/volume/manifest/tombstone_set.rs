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

//! The committed tombstones of a table: row id to the commit sequence that
//! made it. The writer appends to one table its readers hold; what comes
//! after a reader's bound is not in its set, so an addition copies nothing.

use std::sync::atomic::{AtomicI64, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, OnceLock};

use crate::common::hash::slot_hash;

/// Buckets whose control bytes one word holds
const GROUP: usize = 8;
/// The low bit of each control byte in a word
const LOWS: u64 = 0x0101_0101_0101_0101;
/// The high bit of each control byte, set in an empty bucket. Alone it is
/// the word of a group with none filled
const HIGHS: u64 = 0x8080_8080_8080_8080;
/// Entries of a chunk; a table with room for fewer has one chunk of its size
const CHUNK: usize = 2048;
/// Control words a sweep empties in about the time it takes for an entry
const WORDS_PER_ENTRY: usize = 32;
/// A removal of at least one entry in so many fills the index anew
const SWEPT_FROM: usize = 4;

#[derive(Default)]
struct Entry {
    id: AtomicI64,
    seq: AtomicU64,
}

impl Entry {
    #[inline]
    fn read(&self) -> (i64, u64) {
        (self.id.load(Relaxed), self.seq.load(Relaxed))
    }

    fn write(&self, id: i64, seq: u64) {
        self.id.store(id, Relaxed);
        self.seq.store(seq, Relaxed);
    }
}

/// The entry position of each bucket, by group; before its first, a bucket's
/// is the largest value, past every bound
enum Positions {
    Narrow(Box<[[AtomicU32; GROUP]]>),
    /// For a table whose positions outgrow 32 bits
    Wide(Box<[[AtomicU64; GROUP]]>),
}

impl Positions {
    fn new(groups: usize, wide: bool) -> Self {
        if wide {
            let none = |_| [const { AtomicU64::new(u64::MAX) }; GROUP];
            Self::Wide((0..groups).map(none).collect())
        } else {
            let none = |_| [const { AtomicU32::new(u32::MAX) }; GROUP];
            Self::Narrow((0..groups).map(none).collect())
        }
    }

    #[inline(always)]
    fn get(&self, group: usize, at: usize) -> usize {
        match self {
            Self::Narrow(all) => all[group][at].load(Relaxed) as usize,
            Self::Wide(all) => all[group][at].load(Relaxed) as usize,
        }
    }

    #[inline(always)]
    fn set(&self, (group, at): (usize, usize), position: usize) {
        match self {
            Self::Narrow(all) => all[group][at].store(position as u32, Relaxed),
            Self::Wide(all) => all[group][at].store(position as u64, Relaxed),
        }
    }
}

/// The entries in the order they came and the index over them. A row id's
/// bucket is in the first group, from the one its hash names on, that had an
/// empty bucket when it came: every group before it is full.
///
/// Unless the table and its chunks are held alone, only empty buckets fill
/// and no entry changes. Relaxed loads are enough for that: what a bound
/// covers was written before the lock that handed it over was released
struct Table {
    /// One byte a bucket: the high bit when empty, else seven bits of the row
    /// id's hash. A power of two words
    control: Box<[AtomicU64]>,
    positions: Positions,
    chunks: Box<[OnceLock<Arc<[Entry]>>]>,
    /// Whether the table this one grew from may still have its chunks
    chunks_shared: bool,
}

/// The control byte of a filled bucket for a row id with this hash
#[inline(always)]
fn tag_of(hash: u64) -> u64 {
    hash >> 57
}

/// The high bit of each byte of `word` that is `tag`, and maybe of some
/// above the lowest such byte; never of an empty bucket's
#[inline(always)]
fn tagged(word: u64, tag: u64) -> u64 {
    let differing = word ^ (tag * LOWS);
    differing.wrapping_sub(LOWS) & !differing & HIGHS
}

/// A group with an empty bucket, its control word, and the hash of the row
/// id to go there
struct Vacant {
    group: usize,
    word: u64,
    hash: u64,
}

/// The lowest byte that has its high bit in `highs`
#[inline(always)]
fn first_byte(highs: u64) -> usize {
    highs.trailing_zeros() as usize / 8 % GROUP
}

impl Table {
    /// Room for `entries` in the fewest buckets, an eighth of them empty
    fn new(entries: usize) -> Self {
        Self::narrow_up_to(u32::MAX as usize, entries)
    }

    /// `new` with the largest capacity whose positions are 32 bits wide
    fn narrow_up_to(narrow: usize, entries: usize) -> Self {
        let groups = entries.div_ceil(GROUP - 1).next_power_of_two();
        let capacity = groups * (GROUP - 1);
        Self {
            control: (0..groups).map(|_| AtomicU64::new(HIGHS)).collect(),
            positions: Positions::new(groups, capacity > narrow),
            chunks: (0..capacity.div_ceil(CHUNK))
                .map(|_| OnceLock::new())
                .collect(),
            chunks_shared: false,
        }
    }

    #[inline]
    fn capacity(&self) -> usize {
        self.control.len() * (GROUP - 1)
    }

    #[cold]
    fn new_chunk(&self) -> Arc<[Entry]> {
        let len = self.capacity().min(CHUNK);
        (0..len).map(|_| Entry::default()).collect()
    }

    #[inline]
    fn entry(&self, position: usize) -> Option<&Entry> {
        self.chunks
            .get(position / CHUNK)?
            .get()?
            .get(position % CHUNK)
    }

    /// Where the row id stands among the first `len` entries, and its entry;
    /// else the group whose empty bucket it would take
    #[inline(always)]
    fn find(&self, id: i64, len: usize) -> Result<(usize, &Entry), Vacant> {
        let hash = slot_hash(id);
        let mask = self.control.len() - 1;
        let mut group = hash as usize & mask;
        loop {
            let word = self.control[group].load(Relaxed);
            let mut hits = tagged(word, tag_of(hash));
            while hits != 0 {
                let position = self.positions.get(group, first_byte(hits));
                // A bucket filled after the bound was taken names a chunk
                // this reader may not have
                if position < len
                    && let Some(entry) = self.entry(position)
                    && entry.id.load(Relaxed) == id
                {
                    return Ok((position, entry));
                }
                hits &= hits - 1;
            }
            if word & HIGHS != 0 {
                return Err(Vacant { group, word, hash });
            }
            group = (group + 1) & mask;
        }
    }

    /// Which of `ids`, 64 at most, stand among the first `len` entries with a
    /// sequence that `sees` accepts: bit 0 for the first
    #[inline(always)]
    fn among(&self, ids: &[i64], len: usize, sees: impl Fn(u64) -> bool) -> u64 {
        let search = |id| {
            let found = self.find_out_of_line(id, len);
            found.is_some_and(|entry| sees(entry.seq.load(Relaxed)))
        };
        // From the last on, so each shifts those after it up
        let ids = ids.iter().rev();
        let Positions::Narrow(positions) = &self.positions else {
            return ids.fold(0, |found, &id| found << 1 | u64::from(search(id)));
        };
        // What every search reads of the table, taken once
        let (control, chunks) = (&self.control[..], &self.chunks[..]);
        let (positions, mask) = (&positions[..control.len()], control.len() - 1);
        let mut found = 0;
        'ids: for &id in ids {
            found <<= 1;
            let hash = slot_hash(id);
            let group = hash as usize & mask;
            let word = control[group].load(Relaxed);
            let mut hits = tagged(word, tag_of(hash));
            while hits != 0 {
                let position = positions[group][first_byte(hits)].load(Relaxed) as usize;
                if position < len
                    && let Some(chunk) = chunks.get(position / CHUNK)
                    && let Some(chunk) = chunk.get()
                    && let Some(entry) = chunk.get(position % CHUNK)
                    && entry.id.load(Relaxed) == id
                {
                    found |= u64::from(sees(entry.seq.load(Relaxed)));
                    continue 'ids;
                }
                hits &= hits - 1;
            }
            // Few ids went past the group their hash names
            if word & HIGHS == 0 {
                found |= u64::from(search(id));
            }
        }
        found
    }

    #[cold]
    #[inline(never)]
    fn find_out_of_line(&self, id: i64, len: usize) -> Option<&Entry> {
        self.find(id, len).ok().map(|(_, entry)| entry)
    }

    /// Writes an entry at a position no bound covers, then its bucket. Only
    /// the one writer of the table calls it, with room for the entry
    #[inline(always)]
    fn append(&self, vacant: Vacant, position: usize, id: i64, seq: u64) {
        let chunk = self.chunks[position / CHUNK].get_or_init(|| self.new_chunk());
        chunk[position % CHUNK].write(id, seq);
        self.fill(vacant, position);
    }

    /// The group whose empty bucket a row id the table does not have takes
    #[inline]
    fn vacant(&self, id: i64) -> Vacant {
        let hash = slot_hash(id);
        let mask = self.control.len() - 1;
        let mut group = hash as usize & mask;
        loop {
            let word = self.control[group].load(Relaxed);
            if word & HIGHS != 0 {
                return Vacant { group, word, hash };
            }
            group = (group + 1) & mask;
        }
    }

    #[inline]
    fn fill(&self, Vacant { group, word, hash }: Vacant, position: usize) {
        let at = first_byte(word & HIGHS);
        self.positions.set((group, at), position);
        let filled = (0x80 | tag_of(hash)) << (at * 8);
        self.control[group].store(word ^ filled, Relaxed);
    }

    /// The group and the bucket there of the row id whose position `is` accepts
    #[inline(always)]
    fn bucket_of(&self, id: i64, is: impl Fn(usize) -> bool) -> Option<(usize, usize)> {
        let hash = slot_hash(id);
        let mask = self.control.len() - 1;
        let mut group = hash as usize & mask;
        loop {
            let word = self.control[group].load(Relaxed);
            let mut hits = tagged(word, tag_of(hash));
            while hits != 0 {
                let at = first_byte(hits);
                if is(self.positions.get(group, at)) {
                    return Some((group, at));
                }
                hits &= hits - 1;
            }
            if word & HIGHS != 0 {
                return None;
            }
            group = (group + 1) & mask;
        }
    }

    /// Empties a bucket. When its group was full, a later row id may have
    /// gone past it: the first such takes the bucket, and its own is emptied
    /// the same way
    fn unlink(&mut self, bucket: (usize, usize)) {
        let mask = self.control.len() - 1;
        let mut hole = bucket;
        'emptying: loop {
            let mut group = hole.0;
            let mut full = *self.control[group].get_mut() & HIGHS == 0;
            while full {
                group = (group + 1) & mask;
                let word = *self.control[group].get_mut();
                for at in 0..GROUP {
                    let bits = (word >> (at * 8)) & 0xff;
                    if bits & 0x80 != 0 {
                        continue;
                    }
                    let position = self.positions.get(group, at);
                    let Some(id) = self.entry(position).map(|e| e.id.load(Relaxed)) else {
                        continue;
                    };
                    let home = slot_hash(id) as usize & mask;
                    let came = group.wrapping_sub(home) & mask;
                    if came >= group.wrapping_sub(hole.0) & mask {
                        self.set_control(hole, bits);
                        self.positions.set(hole, position);
                        hole = (group, at);
                        continue 'emptying;
                    }
                }
                full = word & HIGHS == 0;
            }
            self.set_control(hole, 0x80);
            return;
        }
    }

    fn set_control(&mut self, (group, at): (usize, usize), bits: u64) {
        let word = self.control[group].get_mut();
        *word = *word & !(0xff << (at * 8)) | bits << (at * 8);
    }

    /// Whether no other table has a chunk of this one. Only a growth shares
    /// them, so once alone they stay so until the next
    fn has_its_chunks_alone(&mut self) -> bool {
        if self.chunks_shared {
            let mut chunks = self.chunks.iter_mut().filter_map(OnceLock::get_mut);
            self.chunks_shared = chunks.any(|chunk| Arc::get_mut(chunk).is_none());
        }
        !self.chunks_shared
    }

    /// Takes every entry of row id `doomed` out of the first `len`, the rest
    /// staying in their order, and fills the index anew
    fn sweep(&mut self, len: usize, doomed: i64) {
        #[cfg(test)]
        SWEPT_WORDS.with(|words| words.set(words.get() + self.control.len()));
        for word in &mut self.control {
            *word.get_mut() = HIGHS;
        }
        let mut kept = 0;
        for position in 0..len {
            let Some((id, seq)) = self.entry(position).map(Entry::read) else {
                break;
            };
            if id == doomed {
                continue;
            }
            if let Some(entry) = self.entry(kept).filter(|_| kept != position) {
                entry.write(id, seq);
            }
            self.fill(self.vacant(id), kept);
            kept += 1;
        }
    }

    /// Takes out the entry of `bucket` and puts the one at `last` in its
    /// place; for a table that has its chunks alone
    fn remove(&mut self, bucket: (usize, usize), last: usize) {
        let position = self.positions.get(bucket.0, bucket.1);
        self.unlink(bucket);
        if position != last
            && let Some((id, seq)) = self.entry(last).map(Entry::read)
        {
            if let Some(bucket) = self.bucket_of(id, |at| at == last) {
                self.positions.set(bucket, position);
            }
            if let Some(entry) = self.entry(position) {
                entry.write(id, seq);
            }
        }
    }
}

/// A chunk of `len` entries that starts with those of `chunk`
fn copy_of(chunk: &[Entry], len: usize) -> Arc<[Entry]> {
    (0..len)
        .map(|at| {
            let entry = Entry::default();
            if let Some((id, seq)) = chunk.get(at).map(Entry::read) {
                entry.write(id, seq);
            }
            entry
        })
        .collect()
}

/// Committed tombstones as of one moment, row id to commit sequence. A copy
/// costs a reference count, and later commits do not show in it
#[derive(Clone, Default)]
pub struct TombstoneSet {
    /// None while there is no tombstone: a copy then touches no count that
    /// other readers do
    table: Option<Arc<Table>>,
    /// The entries of the table that are in the set. With no table, how often
    /// the writer's last tombstone went: an empty set taken before tombstones
    /// came and went is not the one after
    bound: usize,
}

impl TombstoneSet {
    #[inline]
    pub fn len(&self) -> usize {
        self.table.as_ref().map_or(0, |_| self.bound)
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.table.is_none()
    }

    /// The commit sequence of the row id's tombstone
    #[inline(always)]
    pub fn get(&self, id: &i64) -> Option<u64> {
        let (_, entry) = self.find(*id)?;
        Some(entry.seq.load(Relaxed))
    }

    #[inline(always)]
    pub fn contains_key(&self, id: &i64) -> bool {
        self.find(*id).is_some()
    }

    /// Which of `ids`, 64 at most, have a tombstone whose commit sequence
    /// `sees` accepts: bit 0 for the first
    #[inline]
    pub(crate) fn among(&self, ids: &[i64], sees: impl Fn(u64) -> bool) -> u64 {
        debug_assert!(ids.len() <= 64);
        (self.table.as_ref()).map_or(0, |table| table.among(ids, self.bound, sees))
    }

    /// Where the row id stands, and its entry
    #[inline(always)]
    fn find(&self, id: i64) -> Option<(usize, &Entry)> {
        self.table.as_ref()?.find(id, self.bound).ok()
    }

    /// Every (row id, commit sequence), in no order to rely on
    pub fn iter(&self) -> impl Iterator<Item = (i64, u64)> + '_ {
        self.chunks().flatten()
    }

    /// `iter` in runs of at most `CHUNK`, for a loop that a step across them
    /// would slow
    pub(crate) fn chunks(
        &self,
    ) -> impl Iterator<Item = impl ExactSizeIterator<Item = (i64, u64)> + '_> + '_ {
        let chunks = self.table.as_ref().map_or(&[][..], |table| &table.chunks);
        let mut left = self.bound;
        chunks.iter().map_while(move |chunk| {
            let chunk = chunk.get().filter(|_| left > 0)?;
            let run = &chunk[..left.min(chunk.len())];
            left -= run.len();
            Some(run.iter().map(Entry::read))
        })
    }

    /// Whether both hold as many entries of one table, or are empty with no
    /// tombstone added and removed between them: asked without reading one
    pub fn is_same(&self, other: &Self) -> bool {
        self.bound == other.bound
            && match (&self.table, &other.table) {
                (Some(table), Some(others)) => Arc::ptr_eq(table, others),
                (None, None) => true,
                _ => false,
            }
    }
}

impl std::fmt::Debug for TombstoneSet {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_map().entries(self.iter()).finish()
    }
}

impl FromIterator<(i64, u64)> for TombstoneSet {
    fn from_iter<I: IntoIterator<Item = (i64, u64)>>(tombstones: I) -> Self {
        Tombstones::from_iter(tombstones).set
    }
}

/// The one writer of a table's tombstones. Reads go to the set it holds now
#[derive(Default)]
pub(super) struct Tombstones {
    set: TombstoneSet,
    /// How often `clear` took the table away
    emptied: usize,
}

impl std::ops::Deref for Tombstones {
    type Target = TombstoneSet;

    #[inline]
    fn deref(&self) -> &TombstoneSet {
        &self.set
    }
}

impl FromIterator<(i64, u64)> for Tombstones {
    fn from_iter<I: IntoIterator<Item = (i64, u64)>>(tombstones: I) -> Self {
        let tombstones = tombstones.into_iter();
        let mut all = Self::default();
        if let room @ 1.. = tombstones.size_hint().0 {
            all.set.table = Some(Arc::new(Table::new(room)));
        }
        for (id, seq) in tombstones {
            all.insert(id, seq);
        }
        all
    }
}

impl Tombstones {
    /// The tombstones of now, for a reader to keep
    #[inline]
    pub(super) fn snapshot(&self) -> TombstoneSet {
        self.set.clone()
    }

    /// Adds a tombstone, or gives one its new sequence, and returns the
    /// sequence it had
    pub(super) fn insert(&mut self, id: i64, seq: u64) -> Option<u64> {
        if let Some(table) = &self.set.table {
            let len = self.set.bound;
            match table.find(id, len) {
                Ok((position, entry)) => {
                    let old = entry.seq.load(Relaxed);
                    if old != seq {
                        self.restamp(position, id, seq);
                    }
                    return Some(old);
                }
                Err(vacant) if len < table.capacity() => {
                    table.append(vacant, len, id, seq);
                    self.set.bound = len + 1;
                    return None;
                }
                Err(_) => {}
            }
        }
        let len = self.set.len();
        let table = self.grow();
        table.append(table.vacant(id), len, id, seq);
        self.set.bound = len + 1;
        None
    }

    /// The table, while no reader has it nor any chunk of it
    fn alone(&mut self) -> Option<&mut Table> {
        let table = Arc::get_mut(self.set.table.as_mut()?)?;
        table.has_its_chunks_alone().then_some(table)
    }

    #[cold]
    fn restamp(&mut self, position: usize, id: i64, seq: u64) {
        if self.alone().is_none() {
            count_rebuild(Rebuild::Restamp);
            self.rebuild(self.set.len(), |_| true);
        }
        if let Some(entry) = self.set.table.as_ref().and_then(|t| t.entry(position)) {
            entry.write(id, seq);
        }
    }

    /// Puts a table of twice the room in place, over the same chunks; the
    /// first table when there is none
    #[cold]
    fn grow(&mut self) -> &Table {
        count_rebuild(Rebuild::Growth);
        let mut table = Table::new(self.set.len() + 1);
        let full = table.capacity().min(CHUNK);
        let old = self.set.table.as_ref().map_or(&[][..], |old| &old.chunks);
        for (to, from) in table.chunks.iter_mut().zip(old) {
            if let Some(chunk) = from.get() {
                *to = OnceLock::from(if chunk.len() == full {
                    table.chunks_shared = true;
                    Arc::clone(chunk)
                } else {
                    copy_of(chunk, full)
                });
            }
        }
        // Not a `for` loop: its steps across the chunks cost more than a fold
        let all = self.set.iter().enumerate();
        all.for_each(|(position, (id, _))| table.fill(table.vacant(id), position));
        let table = self.set.table.insert(Arc::new(table));
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::volume::tombstones_grown();
        table
    }

    /// A table of its own with the `kept` entries whose positions `keep`
    /// accepts, in their order; none for no entry
    fn rebuild(&mut self, kept: usize, mut keep: impl FnMut(usize) -> bool) {
        if kept == 0 {
            self.clear();
            return;
        }
        let table = Table::new(kept);
        let mut len = 0;
        for (position, (id, seq)) in self.set.iter().enumerate() {
            if keep(position) {
                table.append(table.vacant(id), len, id, seq);
                len += 1;
            }
        }
        self.set.table = Some(Arc::new(table));
        self.set.bound = len;
    }

    /// Removes every tombstone
    pub(super) fn clear(&mut self) {
        self.emptied += 1;
        self.set = TombstoneSet {
            table: None,
            bound: self.emptied,
        };
    }

    /// Removes the tombstones of the row ids `named`, those given a sequence
    /// only while it is still theirs. In place when the table is held alone,
    /// else into a new one of the size that stays. Returns whether any went
    pub(super) fn remove_each(
        &mut self,
        named: impl ExactSizeIterator<Item = (i64, Option<u64>)>,
    ) -> bool {
        let before = self.set.len();
        let Some(table) = self.alone() else {
            let found = named.filter_map(|(id, seq)| {
                let (position, entry) = self.set.find(id)?;
                let now = entry.seq.load(Relaxed);
                seq.is_none_or(|seq| seq == now).then_some(position)
            });
            let found = found.collect();
            return self.remove_at(found);
        };
        let swept = before + table.control.len() / WORDS_PER_ENTRY;
        let few = named.len() < swept / SWEPT_FROM;
        // The first row id to be swept marks the entries that go: none that stays has it
        let (mut len, mut doomed) = (before, None);
        for (id, seq) in named {
            if doomed == Some(id) {
                continue;
            }
            let entry = |at| table.entry(at);
            let is = |at| entry(at).is_some_and(|entry| entry.id.load(Relaxed) == id);
            let Some(bucket) = table.bucket_of(id, is) else {
                continue;
            };
            let Some(entry) = entry(table.positions.get(bucket.0, bucket.1)) else {
                continue;
            };
            if seq.is_some_and(|seq| seq != entry.seq.load(Relaxed)) {
                continue;
            }
            len -= 1;
            if few {
                table.remove(bucket, len);
            } else {
                entry.id.store(*doomed.get_or_insert(id), Relaxed);
            }
        }
        if len == before {
            return false;
        }
        if len == 0 {
            self.clear();
            return true;
        }
        if let Some(doomed) = doomed {
            table.sweep(before, doomed);
        }
        self.set.bound = len;
        true
    }

    /// Leaves the shared table to its readers for a new one without the
    /// entries at these positions. Returns whether there were any
    fn remove_at(&mut self, mut positions: Vec<usize>) -> bool {
        positions.sort_unstable();
        positions.dedup();
        if positions.is_empty() {
            return false;
        }
        count_rebuild(Rebuild::Removal);
        let kept = self.set.len() - positions.len();
        let mut gone = positions.into_iter().peekable();
        self.rebuild(kept, |position| gone.next_if_eq(&position).is_none());
        true
    }
}

/// Why a table was built anew
#[derive(Clone, Copy)]
enum Rebuild {
    Growth,
    Removal,
    Restamp,
}

#[inline]
fn count_rebuild(_cause: Rebuild) {
    #[cfg(any(test, feature = "test-failpoints"))]
    crate::storage::failpoints::volume::TOMBSTONE_REBUILDS[_cause as usize].fetch_add(1, Relaxed);
}

#[cfg(test)]
thread_local! {
    /// Control words the sweeps on this thread wrote
    static SWEPT_WORDS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
mod tests;
