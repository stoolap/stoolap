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

//! The map of tracked transactions and the lists kept under its lock.

use smallvec::SmallVec;

use super::spans::StampSpans;
use super::status::TxnState;
use super::view::LiveView;
use crate::common::I64Map;
use crate::storage::mvcc::version_store::ParkedPublication;

/// The transactions map and what is kept beside it under the same lock
pub(super) struct TxnTable {
    /// All tracked transactions (Active, Committing, Aborted).
    /// Committed transactions are REMOVED from this map.
    map: I64Map<TxnState>,
    /// The commit sequences of transactions committing and not yet complete
    pub(super) committing: SmallVec<[i64; 4]>,
    /// The statement views alive now
    pub(super) views: SmallVec<[LiveView; 4]>,
    /// The id the next statement view takes
    pub(super) next_view_id: u64,
    /// The commit sequences of committed ids the status table holds no slot
    /// for, kept until no live view or base can ask about them
    pub(super) slotless: I64Map<i64>,
    /// Publications made outside a transaction's commit while it was open,
    /// in the order they began, settled by its end
    pub(super) parked: I64Map<ParkedList>,
    /// The versioned commit in flight, and the spans of the completed ones
    pub(super) spans: StampSpans,
}

/// The publications one transaction made outside its commit
#[derive(Default)]
pub(super) struct ParkedList {
    /// A place per publication, taken as it begins, filled as it parks;
    /// with the id of the store it publishes to, when it was given
    pub(super) places: Vec<(Option<u64>, Option<ParkedPublication>)>,
    /// Places taken and not yet filled
    pub(super) open: usize,
    /// The transaction ended, rolled back or not, with a place still open:
    /// the publication that fills the last one settles the list
    pub(super) ended: Option<bool>,
    /// The stores a rollback is taking publications back from, left once
    /// the list is settled until the undo is done
    undoing: SmallVec<[Option<u64>; 2]>,
}

impl ParkedList {
    /// Whether a publication changed the store `store_id` and may still be
    /// taken back, or a place not yet filled may change it, as one that
    /// named no store may publish to any. A committed transaction's filled
    /// places changed rows its commit made committed
    pub(super) fn publishes_to(&self, store_id: u64) -> bool {
        let names = |id: &Option<u64>| id.is_none_or(|id| id == store_id);
        let committed = self.ended == Some(false);
        (self.undoing.iter()).any(names)
            || (self.places.iter()).any(|(id, place)| {
                names(id)
                    && match place {
                        None => true,
                        Some(place) => !committed && place.changed(),
                    }
            })
    }
}

impl TxnTable {
    pub(super) fn with_capacity(capacity: usize, spans: usize) -> Self {
        Self {
            map: I64Map::with_capacity(capacity),
            committing: SmallVec::new(),
            views: SmallVec::new(),
            next_view_id: 0,
            slotless: I64Map::new(),
            parked: I64Map::new(),
            spans: StampSpans::new(spans),
        }
    }

    /// The publications `txn_id` parked, taken as it ends; with one still
    /// being made, left for it to settle
    #[inline]
    pub(super) fn take_parked(&mut self, txn_id: i64, rolled_back: bool) -> Option<ParkedList> {
        if self.parked.is_empty() {
            return None;
        }
        let list = self.parked.get_mut(txn_id)?;
        // A rollback's mark on the stores it undoes stays until that undo
        // is done, whatever ends the transaction again meanwhile
        if list.places.is_empty() {
            return None;
        }
        if list.open > 0 {
            list.ended = Some(rolled_back);
            return None;
        }
        self.remove_parked(txn_id, rolled_back)
    }

    /// Removes the publications of `txn_id` to settle them. A rollback
    /// leaves the stores it changed named until [`super::TransactionRegistry::undone`]:
    /// an index build until then would miss the rows the undo brings back
    pub(super) fn remove_parked(&mut self, txn_id: i64, rolled_back: bool) -> Option<ParkedList> {
        let list = self.parked.remove(txn_id)?;
        if rolled_back {
            let undoing: SmallVec<[Option<u64>; 2]> = (list.places.iter())
                .filter(|(_, place)| place.as_ref().is_none_or(ParkedPublication::changed))
                .map(|(id, _)| *id)
                .collect();
            if !undoing.is_empty() {
                let marker = ParkedList {
                    undoing,
                    ..ParkedList::default()
                };
                self.parked.insert(txn_id, marker);
            }
        }
        Some(list)
    }

    /// Ends `seq`'s place among the commits not yet complete
    pub(super) fn uncommitting(&mut self, seq: i64) {
        if let Some(position) = self.committing.iter().position(|&s| s == seq) {
            self.committing.swap_remove(position);
        }
    }

    /// The smallest base any live view was taken at, or None with no view
    pub(super) fn oldest_view_base(&self) -> Option<i64> {
        self.views.iter().map(|view| view.base).min()
    }
}

impl std::ops::Deref for TxnTable {
    type Target = I64Map<TxnState>;
    fn deref(&self) -> &Self::Target {
        &self.map
    }
}

impl std::ops::DerefMut for TxnTable {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.map
    }
}
