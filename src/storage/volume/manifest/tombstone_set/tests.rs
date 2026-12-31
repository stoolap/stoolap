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

/// The sequence `id` gets in these tests
fn seq_of(id: i64) -> u64 {
    id as u64 * 3 + 1
}

fn holding(ids: std::ops::Range<i64>) -> Tombstones {
    ids.map(|id| (id, seq_of(id))).collect()
}

/// An empty writer over `table`
fn over(table: Table) -> Tombstones {
    let mut now = Tombstones::default();
    now.set.table = Some(Arc::new(table));
    now
}

fn remove(now: &mut Tombstones, ids: impl IntoIterator<Item = i64>) -> bool {
    let ids: Vec<i64> = ids.into_iter().collect();
    now.remove_each(ids.iter().map(|&id| (id, None)))
}

fn table_of(set: &TombstoneSet) -> &Arc<Table> {
    set.table.as_ref().unwrap()
}

fn is_one_table(a: &TombstoneSet, b: &TombstoneSet) -> bool {
    Arc::ptr_eq(table_of(a), table_of(b))
}

/// `set` is exactly `ids`, each with its sequence, by every way to ask
fn assert_holds(set: &TombstoneSet, ids: std::ops::Range<i64>, absent: &[i64]) {
    assert_eq!(set.len() as i64, ids.end - ids.start);
    assert_eq!(set.is_empty(), ids.is_empty());
    let mut all: Vec<(i64, u64)> = set.iter().collect();
    all.sort_unstable();
    let expected: Vec<(i64, u64)> = ids.clone().map(|id| (id, seq_of(id))).collect();
    assert_eq!(all, expected);
    for id in ids {
        assert_eq!(set.get(&id), Some(seq_of(id)), "id {id}");
    }
    for id in absent {
        assert_eq!(set.get(id), None, "id {id}");
        assert!(!set.contains_key(id));
    }
}

/// Ids whose first group is the same in every table of up to 1,024 groups,
/// so they fill groups past it
fn colliding(count: usize) -> Vec<i64> {
    let home = |id: i64| slot_hash(id) & 0x3ff;
    let first = home(0);
    (0..).filter(|&id| home(id) == first).take(count).collect()
}

#[test]
fn ids_of_every_sign_are_found_with_their_sequence() {
    let ids = [0, -1, 1, i64::MIN, i64::MAX, 1 << 40, -(1 << 40)];
    let set: TombstoneSet = ids.iter().map(|&id| (id, id as u64)).collect();
    assert_eq!(set.len(), 7);
    for id in ids {
        assert_eq!(set.get(&id), Some(id as u64));
    }
    assert_eq!(set.get(&2), None);
    assert_eq!(TombstoneSet::default().get(&0), None);
}

#[test]
fn a_snapshot_holds_what_was_there_through_every_later_addition() {
    let mut now = Tombstones::default();
    let mut taken = vec![(0, now.snapshot())];
    for id in 0..20_000 {
        now.insert(id, seq_of(id));
        // Around the sizes at which a table grows or a chunk fills
        if [1, 7, 8, 14, 15, 1791, 1792, 1793, 2048, 2049, 7168, 7169].contains(&(id + 1)) {
            taken.push((id + 1, now.snapshot()));
        }
    }
    for (count, set) in &taken {
        assert_holds(set, 0..*count, &[*count, *count + 1, 19_999, -1]);
    }
    assert_holds(&now, 0..20_000, &[20_000, -1]);
}

#[test]
fn an_addition_with_room_shares_the_table_and_a_growth_the_chunks() {
    let mut now = holding(0..5_000);
    let before = now.snapshot();
    now.insert(5_000, 9);
    assert!(is_one_table(&before, &now));
    assert!(!before.is_same(&now), "one more entry is another set");
    assert!(now.is_same(&now.snapshot()));
    let none = TombstoneSet::default();
    assert!(none.is_same(&Tombstones::default().snapshot()));
    assert!(!none.is_same(&now) && !now.is_same(&none));

    for id in 5_001..8_000 {
        now.insert(id, 9);
    }
    assert!(!is_one_table(&before, &now), "it grew");
    let chunks = table_of(&before).chunks.iter();
    for (at, (old, new)) in chunks.zip(&table_of(&now).chunks).enumerate() {
        let (old, new) = (old.get().unwrap(), new.get().unwrap());
        assert!(Arc::ptr_eq(old, new), "the growth copied chunk {at}");
    }
}

#[test]
fn ids_of_one_group_stay_apart_and_out_of_an_older_snapshot() {
    let ids = colliding(60);
    let mut now = over(Table::new(200));
    for &id in &ids[..25] {
        now.insert(id, seq_of(id));
    }
    let old = now.snapshot();
    for &id in &ids[25..50] {
        now.insert(id, seq_of(id));
    }
    assert!(is_one_table(&old, &now), "nothing grew");
    for (at, id) in ids.iter().enumerate() {
        let had = |count: usize| (at < count).then(|| seq_of(*id));
        assert_eq!(old.get(id), had(25), "id {at} before");
        assert_eq!(now.get(id), had(50), "id {at} after");
    }
    let listed: Vec<i64> = old.iter().map(|(id, _)| id).collect();
    assert_eq!(listed, ids[..25]);
}

#[test]
fn ids_asked_for_together_are_those_under_the_bound_that_the_read_sees() {
    // All of one group, so most stand in the groups past it
    let ids = colliding(64);
    for table in [Table::new(200), Table::narrow_up_to(0, 200)] {
        let mut now = over(table);
        for (seq, &id) in ids[..30].iter().enumerate() {
            now.insert(id, seq as u64);
        }
        let old = now.snapshot();
        for (seq, &id) in ids[..50].iter().enumerate().skip(30) {
            now.insert(id, seq as u64);
        }
        assert_eq!(old.among(&ids, |_| true), (1 << 30) - 1);
        assert_eq!(now.among(&ids, |_| true), (1 << 50) - 1);
        assert_eq!(now.among(&ids, |seq| seq >= 47), 0b111 << 47);
        assert_eq!(now.among(&ids[48..53], |_| true), 0b11);
        assert_eq!(now.among(&[], |_| true), 0);
    }
    assert_eq!(TombstoneSet::default().among(&ids, |_| true), 0);
    let every: TombstoneSet = ids.iter().map(|&id| (id, 1)).collect();
    assert_eq!(every.among(&ids, |_| true), u64::MAX);
}

#[test]
fn a_removal_in_place_leaves_every_other_id_found() {
    // One group's overflow and spread ids together, removed one at a time
    let mut left: Vec<i64> = colliding(60);
    left.extend(1_000_000..1_000_100);
    let mut now = over(Table::new(200));
    for &id in &left {
        now.insert(id, seq_of(id));
    }
    let gone_first = left.len() / 3;
    let mut gone = Vec::new();
    while !left.is_empty() {
        let id = left.remove((gone_first + gone.len() * 7) % left.len());
        assert!(remove(&mut now, [id]));
        gone.push(id);
        assert_eq!(now.len(), left.len());
        assert!(left.iter().all(|id| now.get(id) == Some(seq_of(*id))));
        assert!(gone.iter().all(|id| now.get(id).is_none()));
        let words = now.table.iter().flat_map(|table| &table.control);
        let filled: u32 = words.map(|w| (!w.load(Relaxed) & HIGHS).count_ones()).sum();
        assert_eq!(filled as usize, left.len(), "a bucket stayed behind");
    }
}

#[test]
fn a_removal_of_any_share_keeps_the_rest_shared_or_alone() {
    // One by one, half, most and all: in place, or into a new table when a
    // reader has it
    let shares = [5_999, 5_900, 3_000, 1_000, 1, 0];
    let cases = shares.map(|kept| [(kept, false), (kept, true)]);
    for (kept, shared) in cases.into_iter().flatten() {
        let mut now = holding(0..6_000);
        let table = now.table.as_ref().map(Arc::as_ptr);
        let held = shared.then(|| now.snapshot());
        // One of them twice, and one the set does not have
        let gone = (kept..6_000).chain([5_999, 6_000]);
        assert!(remove(&mut now, gone));
        assert_eq!(
            now.table.as_ref().map(Arc::as_ptr) == table,
            !shared && kept > 0,
            "{shared} {kept}"
        );
        assert_holds(&now, 0..kept, &[kept, 5_999]);
        let words = now.table.iter().flat_map(|table| &table.control);
        let filled: u32 = words.map(|w| (!w.load(Relaxed) & HIGHS).count_ones()).sum();
        assert_eq!(filled as i64, kept, "a bucket stayed behind");
        let between = now.snapshot();
        for id in kept..6_000 {
            now.insert(id, seq_of(id));
        }
        assert_holds(&between, 0..kept, &[kept, 5_999]);
        assert_holds(&now, 0..6_000, &[6_000]);
        if let Some(held) = held {
            assert_holds(&held, 0..6_000, &[6_000]);
        }
        assert!(!remove(&mut now, [6_000]), "none to remove");
        assert!(!remove(&mut now, []), "none named");
    }
}

#[test]
fn a_removal_from_a_table_grown_for_many_more_does_not_sweep_it() {
    let swept = || SWEPT_WORDS.with(std::cell::Cell::get);
    // One of two, more than a quarter, and all: each few against the table's words
    for (left, gone) in [(2, 1), (1_000, 300), (100, 100)] {
        let mut now = holding(0..100_000);
        let table = Arc::as_ptr(table_of(&now));
        let words = table_of(&now).control.len();
        let before = swept();
        assert!(remove(&mut now, left..100_000));
        assert_eq!(swept() - before, words, "most of a full table is swept");
        assert_eq!(Arc::as_ptr(table_of(&now)), table, "in place");

        let before = swept();
        assert!(remove(&mut now, (0..gone).chain([0])));
        assert_eq!(swept() - before, 0, "{gone} of {left}");
        assert_holds(&now, gone..left, &[0, gone - 1, left]);
    }
}

#[test]
fn a_removal_by_sequence_leaves_the_newer_ones() {
    // Few of them, and most
    for named in [100, 5_000] {
        let mut now = holding(0..6_000);
        now.insert(7, 999_999);
        let applied: Vec<_> = (0..named).map(|id| (id, Some(seq_of(id)))).collect();
        assert!(now.remove_each(applied.into_iter()));
        assert_eq!(now.len() as i64, 6_000 - named + 1);
        assert_eq!((now.get(&7), now.get(&8)), (Some(999_999), None));
        assert!((named..6_000).all(|id| now.get(&id) == Some(seq_of(id))));
    }
}

#[test]
fn a_tombstone_of_the_largest_sequence_stays_and_goes_like_any_other() {
    let seq = |id: i64| if id % 2 == 0 { u64::MAX } else { seq_of(id) };
    // One, a few, most and all of a hundred
    for gone in [1, 10, 60, 100] {
        for (shared, by_sequence) in [(false, false), (false, true), (true, false), (true, true)] {
            let mut now: Tombstones = (0..100).map(|id| (id, seq(id))).collect();
            let held = shared.then(|| now.snapshot());
            // The first of them once more at the end
            let named: Vec<_> = (0..gone)
                .chain([0])
                .map(|id| (id, by_sequence.then(|| seq(id))))
                .collect();
            assert!(now.remove_each(named.into_iter()));
            assert_eq!(now.len() as i64, 100 - gone);
            for id in 0..100 {
                assert_eq!(now.get(&id), (id >= gone).then(|| seq(id)), "id {id}");
            }
            let mut left: Vec<_> = now.iter().collect();
            left.sort_unstable();
            assert!(left.into_iter().eq((gone..100).map(|id| (id, seq(id)))));
            if let Some(held) = held {
                assert_eq!((held.len(), held.get(&0)), (100, Some(u64::MAX)));
            }
        }
    }
}

#[test]
fn an_empty_set_is_not_the_one_from_before_tombstones_came_and_went() {
    let mut now = Tombstones::default();
    let before = now.snapshot();
    assert!(before.is_same(&now));
    now.insert(1, 5);
    assert!(remove(&mut now, [1]));
    let between = now.snapshot();
    assert!(between.is_empty() && !before.is_same(&between));
    assert!(between.is_same(&now));
    now.insert(2, 6);
    now.clear();
    assert!(now.is_empty() && !between.is_same(&now));
}

/// An old snapshot, and the table grown from its own with no reader yet: the
/// two share chunks
fn grown_past_a_snapshot() -> (TombstoneSet, Tombstones) {
    let mut now = holding(0..3_584);
    let old = now.snapshot();
    now.insert(3_584, seq_of(3_584));
    assert_eq!(Arc::strong_count(table_of(&now)), 1, "held alone");
    let last = |set: &TombstoneSet| Arc::clone(table_of(set).chunks[1].get().unwrap());
    assert!(Arc::ptr_eq(&last(&old), &last(&now)), "one chunk for both");
    (old, now)
}

#[test]
fn a_new_sequence_after_a_growth_does_not_reach_the_old_snapshot() {
    let (old, mut now) = grown_past_a_snapshot();
    assert_eq!(now.insert(5, 77), Some(16));
    assert_eq!(now.get(&5), Some(77));
    assert_holds(&old, 0..3_584, &[3_584]);
}

#[test]
fn a_removal_after_a_growth_does_not_reach_the_old_snapshot() {
    let (old, mut now) = grown_past_a_snapshot();
    assert!(remove(&mut now, [5]));
    assert_eq!((now.get(&5), now.len()), (None, 3_584));
    assert_holds(&old, 0..3_584, &[3_584]);
}

#[test]
fn an_addition_over_a_removed_last_entry_does_not_reach_the_old_snapshot() {
    let (old, mut now) = grown_past_a_snapshot();
    assert!(remove(&mut now, [3_584]));
    assert!(remove(&mut now, [3_583]));
    assert_eq!(now.insert(-9, 1), None);
    assert_eq!((now.get(&-9), now.get(&3_583)), (Some(1), None));
    assert_holds(&old, 0..3_584, &[3_584, -9]);
}

#[test]
fn a_grown_table_changes_in_place_once_the_old_snapshot_is_gone() {
    for old_is_held in [true, false] {
        let (old, mut now) = grown_past_a_snapshot();
        let held = old_is_held.then_some(old);
        let before = Arc::as_ptr(table_of(&now));
        now.insert(5, 77);
        assert_eq!(Arc::as_ptr(table_of(&now)) == before, !old_is_held);
        // Its chunks are its own from here on, with the old snapshot or not
        let before = Arc::as_ptr(table_of(&now));
        now.insert(6, 78);
        assert!(remove(&mut now, [0]));
        assert_eq!(Arc::as_ptr(table_of(&now)), before);
        drop(held);
    }
}

#[test]
fn a_new_sequence_in_a_shared_table_is_not_seen_by_its_reader() {
    let mut now = holding(0..100);
    let old = now.snapshot();
    assert_eq!(now.insert(7, 22), Some(22), "the same sequence");
    assert!(old.is_same(&now), "changes nothing");
    assert_eq!(now.insert(7, 5), Some(22));
    assert!(!old.is_same(&now));
    assert_eq!((old.get(&7), now.get(&7)), (Some(22), Some(5)));
    assert_holds(&old, 0..100, &[100]);
}

#[test]
fn positions_of_both_widths_read_back() {
    let narrow = Positions::new(1, false);
    let wide = Positions::new(1, true);
    // No bucket filled yet: past every position each width is used for
    let last = u32::MAX as usize - 1;
    assert_eq!((narrow.get(0, 7), wide.get(0, 7)), (last + 1, usize::MAX));
    narrow.set((0, 7), last);
    assert_eq!((narrow.get(0, 7), narrow.get(0, 6)), (last, last + 1));
    #[cfg(target_pointer_width = "64")]
    for position in [last, last + 1, last + 2, 1 << 40] {
        wide.set((0, 7), position);
        assert_eq!((wide.get(0, 7), wide.get(0, 6)), (position, usize::MAX));
    }

    let mut now = over(Table::narrow_up_to(0, 5_000));
    assert!(matches!(table_of(&now).positions, Positions::Wide(_)));
    for id in 0..5_000 {
        now.insert(id, seq_of(id));
    }
    assert_holds(&now, 0..5_000, &[5_000]);
    assert!(remove(&mut now, 4_000..5_000));
    assert_holds(&now, 0..4_000, &[4_000, 4_999]);
}

#[test]
fn readers_see_the_prefix_of_their_bound_while_the_writer_appends() {
    use std::sync::atomic::AtomicBool;
    const LAST: i64 = 60_000;
    let shared = parking_lot::RwLock::new(Tombstones::default());
    let done = AtomicBool::new(false);
    let started = std::sync::Barrier::new(4);
    std::thread::scope(|threads| {
        for reader in 0..3_i64 {
            let (shared, done, started) = (&shared, &done, &started);
            threads.spawn(move || {
                started.wait();
                let mut probe = reader;
                let mut last_seen = 0;
                loop {
                    let ended = done.load(std::sync::atomic::Ordering::Acquire);
                    let set = shared.read().snapshot();
                    let bound = set.len() as i64;
                    assert!(bound >= last_seen);
                    last_seen = bound;
                    // The newest below the bound, those just past it, and a
                    // walk of others
                    for id in (bound - 20).max(0)..bound + 20 {
                        assert_eq!(set.get(&id), (id < bound).then(|| seq_of(id)));
                    }
                    for _ in 0..50 {
                        probe = (probe * 31 + 17) % LAST;
                        assert_eq!(set.get(&probe), (probe < bound).then(|| seq_of(probe)));
                    }
                    if bound % 16 == reader {
                        assert!(set.iter().eq((0..bound).map(|id| (id, seq_of(id)))));
                    }
                    if ended {
                        break;
                    }
                }
                assert_eq!(last_seen, LAST);
            });
        }
        started.wait();
        for id in 0..LAST {
            shared.write().insert(id, seq_of(id));
        }
        done.store(true, std::sync::atomic::Ordering::Release);
    });
}
