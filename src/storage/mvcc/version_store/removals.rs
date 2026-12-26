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

use std::sync::atomic::Ordering;
use std::sync::Arc;

use crate::core::{Error, Value};
use crate::storage::mvcc::registry::StatementView;
use crate::storage::Index;
use smallvec::SmallVec;

use super::VersionStore;

/// The batch path's remove list for one index, shared by its undo and the
/// removal history
pub(super) type RemoveList = Arc<Vec<(i64, Vec<Value>)>>;

/// Bytes of ended removals a store keeps for older views
const REMOVAL_HISTORY_BYTES: usize = 1 << 20;

/// How long a failed commit's put-back waits for an entry holding its key
/// to leave
pub(super) const RESTORE_WAIT: std::time::Duration = std::time::Duration::from_secs(2);

/// Removed entries an index probe under a view reads back at most; past
/// it the probe declines and the statement scans
const REMOVAL_PROBE_CAP: usize = 256;

/// The keys one commit takes out of the hot indexes, published before the
/// first goes: a view that does not see the commit finds its rows by them
pub struct Removals {
    pub(super) seq: i64,
    entries: usize,
    bytes: usize,
    lists: SmallVec<[(u64, RemovedKeys); 2]>,
    /// The places of the keys by their index and hash, built by the first
    /// unique check that looks a key up in a record past `HASHED_REMOVALS`
    by_key: std::sync::OnceLock<RemovalsByKey>,
}

/// Each removed key's place, its list and its position there, by the
/// key's index and the key's hash
type RemovalsByKey = ahash::AHashMap<(u64, u64), SmallVec<[(u32, u32); 1]>>;

/// Removals past which a key check hashes the record once, not scan it
pub(super) const HASHED_REMOVALS: usize = 64;

/// The hash a removed key is found by in `RemovalsByKey`
fn removed_key_hash(key: &[Value]) -> u64 {
    ahash::RandomState::with_seeds(1, 2, 3, 4).hash_one(key)
}

enum RemovedKeys {
    Row(i64, SmallVec<[Value; 2]>),
    /// A batch's list and the runs of it the index never held
    Batch(RemoveList, Box<[std::ops::Range<usize>]>),
}

/// Whether the index held the entry at `position` of a batch whose
/// never-held runs are `unheld`
fn is_held(unheld: &[std::ops::Range<usize>], position: usize) -> bool {
    !unheld.iter().any(|run| run.contains(&position))
}

/// How the removal history names an index's keys
pub(super) enum HistoryName {
    /// By the identity the store keeps across a rename
    Named(u64),
    /// Not at all: no probe reads these keys back (HNSW)
    Unread,
    /// It cannot: the index has no identity yet
    Unnamed,
}

/// What `key` holds in memory: 16 bytes a value, the heap of a long text
/// or of an extension value (JSON, vectors), and the spilled storage of
/// `capacity` values
fn key_bytes(key: &[Value], capacity: usize) -> usize {
    let heap: usize = key
        .iter()
        .map(|value| match value {
            Value::Text(text) if text.is_heap() => text.len(),
            Value::Extension(payload) => payload.len(),
            _ => 0,
        })
        .sum();
    capacity * std::mem::size_of::<Value>() + heap
}

impl Removals {
    pub(crate) fn new(seq: i64) -> Self {
        Self {
            seq,
            entries: 0,
            bytes: std::mem::size_of::<Self>(),
            lists: SmallVec::new(),
            by_key: std::sync::OnceLock::new(),
        }
    }

    /// The row the commit took `key` of the index `identity` from, if it did:
    /// a row the index never held, which a batch names too, holds no key
    pub(super) fn row_of_key(&self, identity: u64, key: &[Value]) -> Option<i64> {
        let at = |list: usize, position: usize| -> (i64, &[Value]) {
            match &self.lists[list].1 {
                RemovedKeys::Row(row_id, key) => (*row_id, key),
                RemovedKeys::Batch(batch, _) => (batch[position].0, &batch[position].1),
            }
        };
        if self.entries <= HASHED_REMOVALS {
            return (self.lists.iter())
                .filter(|(list_identity, _)| *list_identity == identity)
                .find_map(|(_, keys)| match keys {
                    RemovedKeys::Row(row_id, removed) => (removed[..] == *key).then_some(*row_id),
                    RemovedKeys::Batch(batch, unheld) => (batch.iter().enumerate())
                        .find(|(position, (_, removed))| {
                            removed[..] == *key && is_held(unheld, *position)
                        })
                        .map(|(_, (row_id, _))| *row_id),
                });
        }
        let by_key = self.by_key.get_or_init(|| {
            let mut by_key = RemovalsByKey::default();
            for (list, (identity, keys)) in self.lists.iter().enumerate() {
                let mut place = |position: usize, key: &[Value]| {
                    (by_key
                        .entry((*identity, removed_key_hash(key)))
                        .or_default())
                    .push((list as u32, position as u32));
                };
                match keys {
                    RemovedKeys::Row(_, key) => place(0, key),
                    RemovedKeys::Batch(batch, unheld) => {
                        // The runs are in order: one walk passes them
                        let mut runs = unheld.iter().peekable();
                        for (position, (_, key)) in batch.iter().enumerate() {
                            while runs.next_if(|run| run.end <= position).is_some() {}
                            if !runs.peek().is_some_and(|run| run.contains(&position)) {
                                place(position, key);
                            }
                        }
                    }
                }
            }
            by_key
        });
        let places = by_key.get(&(identity, removed_key_hash(key)))?;
        places.iter().find_map(|&(list, position)| {
            let (row_id, removed) = at(list as usize, position as usize);
            (removed == key).then_some(row_id)
        })
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.entries == 0
    }

    pub(super) fn push_row(&mut self, identity: u64, row_id: i64, key: SmallVec<[Value; 2]>) {
        let spilled = if key.spilled() { key.capacity() } else { 0 };
        self.bytes += std::mem::size_of::<(u64, RemovedKeys)>() + key_bytes(&key, spilled);
        self.entries += 1;
        self.lists.push((identity, RemovedKeys::Row(row_id, key)));
    }

    pub(super) fn push_batch(
        &mut self,
        identity: u64,
        list: RemoveList,
        unheld: &[std::ops::Range<usize>],
    ) {
        let entry = std::mem::size_of::<(i64, Vec<Value>)>();
        self.bytes += std::mem::size_of::<(u64, RemovedKeys)>()
            + list.capacity() * entry
            + std::mem::size_of_val(unheld)
            + list
                .iter()
                .map(|(_, key)| key_bytes(key, key.capacity()))
                .sum::<usize>();
        self.entries += list.len();
        let unheld = unheld.into();
        self.lists
            .push((identity, RemovedKeys::Batch(list, unheld)));
    }

    /// Hands `found` the row ids whose key in the index `identity`
    /// satisfies `matches`
    pub(crate) fn each_matching(
        &self,
        identity: u64,
        matches: &dyn Fn(&[Value]) -> bool,
        found: &mut dyn FnMut(i64),
    ) {
        for (list_identity, keys) in &self.lists {
            if *list_identity != identity {
                continue;
            }
            match keys {
                RemovedKeys::Row(row_id, key) => {
                    if matches(key) {
                        found(*row_id);
                    }
                }
                RemovedKeys::Batch(list, _) => {
                    for (row_id, key) in list.iter() {
                        if matches(key) {
                            found(*row_id);
                        }
                    }
                }
            }
        }
    }
}

/// The removals of the commits publishing on a store, and of those that
/// ended, kept within a byte budget for the views that do not see them
pub(super) struct RemovalHistory {
    publishing: SmallVec<[Arc<Removals>; 2]>,
    /// Each ended record with the sequence current when it ended and the
    /// entries appended up to and with it
    ended: std::collections::VecDeque<(i64, u64, Arc<Removals>)>,
    appended: u64,
    bytes: usize,
    /// The largest stamp of a record dropped for the budget
    evicted_stamp: i64,
}

impl Default for RemovalHistory {
    fn default() -> Self {
        Self {
            publishing: SmallVec::new(),
            ended: std::collections::VecDeque::new(),
            appended: 0,
            bytes: 0,
            evicted_stamp: i64::MIN,
        }
    }
}

impl VersionStore {
    /// Publishes, before a commit takes its first entry out of an index, the
    /// keys it takes out
    pub(crate) fn publish_removals(&self, removals: &Arc<Removals>) {
        self.removal_seq.fetch_max(removals.seq, Ordering::SeqCst);
        let mut history = self.removal_history.write();
        history.publishing.push(Arc::clone(removals));
        self.removals_in_flight.fetch_add(1, Ordering::SeqCst);
    }

    /// The row a commit other than the one at `own_seq` took the key
    /// `values` of the unique `index` from, while that commit is not yet
    /// visible or undone: the row holds the key until then, and a check
    /// judges it as one the index names
    #[inline]
    pub(crate) fn removed_key_holder(
        &self,
        index: &dyn Index,
        values: &[Value],
        own_seq: i64,
    ) -> Option<i64> {
        if self.removals_in_flight.load(Ordering::SeqCst) == 0 {
            return None;
        }
        self.removed_key_holder_in_flight(index, values, own_seq)
    }

    #[cold]
    fn removed_key_holder_in_flight(
        &self,
        index: &dyn Index,
        values: &[Value],
        own_seq: i64,
    ) -> Option<i64> {
        let identity = self.history_identity(index)?;
        let history = self.removal_history.read();
        (history.publishing.iter())
            .filter(|removals| removals.seq != own_seq)
            .find_map(|removals| removals.row_of_key(identity, values))
    }

    /// The commits whose removals ended, counted as each ends: a check that
    /// read the index before one ended and its removals after reads again,
    /// the key it missed being back in the index
    #[inline]
    pub(crate) fn removals_ended(&self) -> u64 {
        self.removals_ended.load(Ordering::SeqCst)
    }

    /// Moves a commit's removals, once it is visible or undone with its
    /// entries put back, among the ended ones, stamped with the sequence
    /// current under the lock, and drops the oldest past the budget
    pub(crate) fn end_removals(&self, removals: &Arc<Removals>) {
        let mut dropped: SmallVec<[Arc<Removals>; 2]> = SmallVec::new();
        {
            let mut history = self.removal_history.write();
            let Some(at) = history
                .publishing
                .iter()
                .position(|held| Arc::ptr_eq(held, removals))
            else {
                return;
            };
            let held = history.publishing.swap_remove(at);
            self.removals_ended.fetch_add(1, Ordering::SeqCst);
            self.removals_in_flight.fetch_sub(1, Ordering::SeqCst);
            let stamp = self
                .visibility_checker
                .as_ref()
                .map_or(i64::MAX, |checker| checker.get_current_sequence());
            history.appended += removals.entries as u64;
            history.bytes += removals.bytes;
            let appended = history.appended;
            history.ended.push_back((stamp, appended, held));
            while history.bytes > REMOVAL_HISTORY_BYTES {
                let Some((stamp, _, oldest)) = history.ended.pop_front() else {
                    break;
                };
                history.bytes -= oldest.bytes;
                history.evicted_stamp = history.evicted_stamp.max(stamp);
                dropped.push(oldest);
            }
        }
        // The keys go outside the lock
        drop(dropped);
    }

    /// Puts back the key `values` a failed commit took out of `index` for
    /// `row_id`. A commit that added the key since, while the published
    /// `removals` were in flight, meets them at the check that follows its
    /// add and takes its entry out: the put-back waits for that, and the
    /// removals end only after it. An entry no commit takes out (an index
    /// that failed to remove it) ends the wait after [`RESTORE_WAIT`]
    pub(crate) fn restore_removed_key(
        &self,
        index: &dyn Index,
        values: &[Value],
        row_id: i64,
        removals: Option<&Removals>,
    ) {
        let mut waits = None;
        let mut deadline = None;
        loop {
            match index.add(values, row_id, row_id) {
                Err(Error::UniqueConstraint { .. }) => {}
                _ => return,
            }
            let waits = *waits.get_or_insert_with(|| {
                index.index_type() != crate::core::IndexType::PrimaryKey
                    && removals.is_some_and(|removals| {
                        self.history_identity(index).is_some_and(|identity| {
                            removals.row_of_key(identity, values) == Some(row_id)
                        })
                    })
            });
            if !waits || index.get_row_ids_equal(values).contains(&row_id) {
                return;
            }
            let now = crate::common::time_compat::Instant::now();
            if now >= *deadline.get_or_insert(now + RESTORE_WAIT) {
                return;
            }
            #[cfg(feature = "test-failpoints")]
            crate::storage::failpoints::mvcc::restore_add_refused();
            std::thread::yield_now();
        }
    }

    /// [`Self::restore_removed_key`] for a batch, put back at once when no
    /// other commit took one of its keys
    pub(crate) fn restore_removed_keys(
        &self,
        index: &dyn Index,
        batch: &[(i64, &[Value])],
        removals: Option<&Removals>,
    ) {
        if batch.is_empty() || index.add_batch_slice(batch).is_ok() {
            return;
        }
        for &(row_id, values) in batch {
            self.restore_removed_key(index, values, row_id, removals);
        }
    }

    /// Hands `out` the removals of the commits `view` does not see, and says
    /// whether those are all of them within the probe budget
    pub(crate) fn removals_unseen(
        &self,
        view: &StatementView,
        out: &mut SmallVec<[Arc<Removals>; 4]>,
    ) -> bool {
        if self.removal_seq.load(Ordering::SeqCst) <= view.floor() {
            #[cfg(feature = "test-failpoints")]
            crate::storage::failpoints::mvcc::removal_history_read(0);
            return true;
        }
        let history = self.removal_history.read();
        if history.evicted_stamp >= view.seq() {
            #[cfg(feature = "test-failpoints")]
            crate::storage::failpoints::mvcc::removal_history_read(2);
            return false;
        }
        let from = history
            .ended
            .partition_point(|(stamp, _, _)| *stamp < view.seq());
        let before = match from {
            0 => history
                .ended
                .front()
                .map_or(history.appended, |(_, upto, first)| {
                    upto - first.entries as u64
                }),
            _ => history.ended[from - 1].1,
        };
        let publishing: usize = history
            .publishing
            .iter()
            .filter(|removals| !view.sees_commit(removals.seq))
            .map(|removals| removals.entries)
            .sum();
        if publishing + (history.appended - before) as usize > REMOVAL_PROBE_CAP {
            #[cfg(feature = "test-failpoints")]
            crate::storage::failpoints::mvcc::removal_history_read(3);
            return false;
        }
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::mvcc::removal_history_read(1);
        out.extend(
            history
                .publishing
                .iter()
                .chain(history.ended.range(from..).map(|(_, _, removals)| removals))
                .filter(|removals| !view.sees_commit(removals.seq))
                .cloned(),
        );
        true
    }
}
