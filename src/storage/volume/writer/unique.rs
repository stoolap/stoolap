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

use std::sync::Arc;

use crate::common::SmartString;
use crate::core::Value;

use super::super::column::ColumnData;

/// A unique index entry: the top 32 bits of its key's hash over the row
/// it names. A hash names candidates only, each checked against its row
pub(crate) type UniqueEntry = u64;

type UniqueIndexMap = crate::common::KeyMap<Vec<usize>, Arc<Vec<UniqueEntry>>>;

/// The hash a unique index files one key cell under: the cell's `Value`
/// hash, so values that compare equal file alike
#[inline]
pub(crate) fn unique_cell_hash(value: &Value) -> u64 {
    use std::hash::BuildHasher;
    crate::common::KeyState::default().hash_one(value)
}

/// The hash of a key whose cells, in column order, hash to `cells`
#[inline]
pub(crate) fn unique_key_hash(cells: impl IntoIterator<Item = u64>) -> u64 {
    use std::hash::Hasher;
    let mut key = crate::common::KeyHasher::default();
    for cell in cells {
        key.write_u64(cell);
    }
    key.finish()
}

/// The entry for row `row` of a key hashing to `hash`
#[inline]
pub(crate) fn unique_entry(hash: u64, row: u32) -> UniqueEntry {
    (hash & !u64::from(u32::MAX)) | u64::from(row)
}

/// The entries in their key hashes' order, rows ascending within one
/// hash: a stable radix sort on the hash bits, 8 at a time
pub(crate) fn sort_unique_entries(entries: Vec<UniqueEntry>) -> Vec<UniqueEntry> {
    let mut entries = entries;
    let mut spare = vec![0; entries.len()];
    for shift in [32, 40, 48, 56] {
        let mut starts = [0usize; 257];
        for &entry in &entries {
            starts[((entry >> shift) & 0xFF) as usize + 1] += 1;
        }
        for digit in 0..256 {
            starts[digit + 1] += starts[digit];
        }
        for &entry in &entries {
            let digit = ((entry >> shift) & 0xFF) as usize;
            spare[starts[digit]] = entry;
            starts[digit] += 1;
        }
        std::mem::swap(&mut entries, &mut spare);
    }
    entries
}

/// The hashes of `column`'s cells from `start` on, one per slot of `out`,
/// as `unique_cell_hash` files them, with `null` set for a NULL cell; a
/// text column's dictionary is hashed once into `dictionary`
pub(super) fn unique_cell_hashes(
    column: &ColumnData,
    start: usize,
    out: &mut [u64],
    null: &mut [bool],
    dictionary: &mut Option<(Arc<[SmartString]>, Vec<u64>)>,
) {
    let cells = out.iter_mut().zip(null.iter_mut()).zip(start..);
    if let ColumnData::Dictionary {
        ids,
        dictionary: entries,
        nulls,
    } = column
    {
        if !dictionary
            .as_ref()
            .is_some_and(|(hashed, _)| Arc::ptr_eq(hashed, entries))
        {
            let hashes = entries
                .iter()
                .map(|entry| unique_cell_hash(&Value::Text(entry.clone())))
                .collect();
            *dictionary = Some((Arc::clone(entries), hashes));
        }
        let hashes = dictionary.as_ref().map_or(&[][..], |(_, hashes)| hashes);
        for ((out, null), row) in cells {
            match nulls[row] {
                true => *null = true,
                false => *out = hashes[ids[row] as usize],
            }
        }
        return;
    }
    for ((out, null), row) in cells {
        match column.is_null(row) {
            true => *null = true,
            false => *out = unique_cell_hash(&column.get_value(row)),
        }
    }
}

/// The entries of `entries` whose key hashes to `hash`, rows ascending
pub(super) fn unique_matches(entries: &[UniqueEntry], hash: u64) -> &[UniqueEntry] {
    let top = hash >> 32;
    let start = entries.partition_point(|&entry| entry >> 32 < top);
    // A key has one entry or a few, next to each other
    let count = entries[start..]
        .iter()
        .take_while(|&&entry| entry >> 32 == top)
        .count();
    &entries[start..start + count]
}

/// A volume's unique indexes and the last eviction pass a lookup used
/// them in, shared by every form of the volume
pub struct UniqueIndexes {
    entries: parking_lot::RwLock<UniqueIndexMap>,
    /// u64::MAX when used since the last pass, and at first, so the first
    /// pass binds it to its own database's epochs; else that pass's epoch
    last_use_epoch: std::sync::atomic::AtomicU64,
}

impl UniqueIndexes {
    pub fn new(entries: UniqueIndexMap) -> Self {
        Self {
            entries: parking_lot::RwLock::new(entries),
            last_use_epoch: std::sync::atomic::AtomicU64::new(u64::MAX),
        }
    }

    pub fn read(&self) -> parking_lot::RwLockReadGuard<'_, UniqueIndexMap> {
        self.entries.read()
    }

    pub fn write(&self) -> parking_lot::RwLockWriteGuard<'_, UniqueIndexMap> {
        self.entries.write()
    }

    pub fn try_write(&self) -> Option<parking_lot::RwLockWriteGuard<'_, UniqueIndexMap>> {
        self.entries.try_write()
    }

    /// Called under a guard of `entries`, which a release waits for
    pub(super) fn mark_used(&self) {
        debug_assert!(
            self.entries.is_locked(),
            "a unique index use is marked outside its guard"
        );
        self.last_use_epoch
            .store(u64::MAX, std::sync::atomic::Ordering::Relaxed);
    }

    /// Whether built indexes went unused for `cycles` passes up to `epoch`;
    /// a use since the last pass starts the count again from this one
    pub(crate) fn idle_for(&self, epoch: u64, cycles: u64) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        let last = self.last_use_epoch.load(Relaxed);
        if last == u64::MAX {
            self.last_use_epoch.store(epoch, Relaxed);
            return false;
        }
        epoch.saturating_sub(last) >= cycles && !self.read().is_empty()
    }

    /// Drop the indexes if they are still idle for the pass at `epoch`: a
    /// lookup, or a later pass restarting the count, keeps them. The map
    /// is freed after the write guard is released
    pub(crate) fn release_if_unused(&self, epoch: u64, cycles: u64) {
        let released = {
            let mut entries = self.entries.write();
            let last = self
                .last_use_epoch
                .load(std::sync::atomic::Ordering::Relaxed);
            if last == u64::MAX || epoch.saturating_sub(last) < cycles {
                return;
            }
            std::mem::take(&mut *entries)
        };
        drop(released);
    }
}

/// What a built unique index answers for a read, see
/// `FrozenVolume::built_unique_candidates`
pub enum UniqueCandidates {
    NotBuilt,
    TooMany,
    Positions(Vec<usize>),
}
