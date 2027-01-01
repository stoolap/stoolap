// Copyright 2026 Stoolap Contributors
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

//! The read side of a table's seal fence. The files of a segment map a thread
//! takes while it holds one, of any table, are kept until it let go of the
//! outermost: the last holder of a retired volume removes its file, and a seal
//! waits meanwhile.

use std::any::Any;
use std::cell::RefCell;
use std::marker::PhantomData;
use std::mem::ManuallyDrop;
use std::sync::{Arc, Weak};

use super::{ColdSegment, SegmentManager};
use crate::common::KeyMap;
use crate::storage::held;

type SegmentMap = Arc<KeyMap<u64, ColdSegment>>;

/// The maps kept whole, for a thread that takes few to allocate nothing
const FEW: usize = 4;

/// What this thread keeps of the segment maps it took under a seal fence. A
/// volume loaded, or a side file built, publishes a map each: past the first
/// few maps only the files new in one are kept
struct Kept {
    few: [Option<SegmentMap>; FEW],
    /// By address
    files: Option<KeyMap<usize, Owner>>,
    /// The map taken last, until `settle` looks into it: that may allocate,
    /// and the map was taken under locks
    taken: Option<SegmentMap>,
    /// Maps settled last and not kept. Weak, each holds its address, so no
    /// other map is taken for it, and none of the volumes
    settled: [Weak<KeyMap<u64, ColdSegment>>; FEW],
    next: usize,
}

/// A volume file, a side file, or a volume that has no file
type Owner = Arc<dyn Any + Send + Sync>;

impl Kept {
    const NONE: Self = Self {
        few: [const { None }; FEW],
        files: None,
        taken: None,
        settled: [const { Weak::new() }; FEW],
        next: 0,
    };

    fn knows(&self, map: &SegmentMap) -> bool {
        let mut whole = self.few.iter().chain([&self.taken]).flatten();
        let mut settled = self.settled.iter();
        whole.any(|kept| Arc::ptr_eq(kept, map))
            || settled.any(|weak| std::ptr::eq(weak.as_ptr(), Arc::as_ptr(map)))
    }

    /// Keeps the files of the map taken last. A map not kept whole comes
    /// back, to go once the list is no longer borrowed
    fn settle(&mut self) -> Option<SegmentMap> {
        let map = self.taken.take()?;
        #[cfg(any(test, feature = "test-failpoints"))]
        crate::storage::failpoints::volume::kept_map_compared();
        let free = self.few.iter().position(Option::is_none);
        for (id, cs) in map.iter() {
            for owner in self.not_held(*id, cs).into_iter().flatten() {
                if let Some(free) = free {
                    self.few[free] = Some(map);
                    return None;
                }
                let files = self.files.get_or_insert_default();
                files.insert(Arc::as_ptr(&owner).addr(), owner);
            }
        }
        self.settled[self.next] = Arc::downgrade(&map);
        self.next = (self.next + 1) % FEW;
        Some(map)
    }

    /// The volume file of `cs`, or its volume without one, and its side file,
    /// each only when nothing kept holds it
    fn not_held(&self, id: u64, cs: &ColdSegment) -> [Option<Owner>; 2] {
        let in_few = |same: &dyn Fn(&ColdSegment) -> bool| {
            let mut few = self.few.iter().flatten();
            few.any(|map| map.get(&id).is_some_and(same))
        };
        let in_files = |at: usize| self.files.as_ref().is_some_and(|f| f.contains_key(&at));
        let same_file = |kept: &ColdSegment| match (&kept.file, &cs.file) {
            (Some(kept), Some(file)) => Arc::ptr_eq(kept, file),
            (_, None) => Arc::ptr_eq(&kept.volume, &cs.volume),
            (None, Some(_)) => false,
        };
        let volume = (!in_few(&same_file))
            .then(|| match &cs.file {
                Some(file) => Arc::clone(file) as Owner,
                None => Arc::clone(&cs.volume) as Owner,
            })
            .filter(|owner| !in_files(Arc::as_ptr(owner).addr()));
        let side = cs.side.as_ref().filter(|side| {
            let same =
                |kept: &ColdSegment| kept.side.as_ref().is_some_and(|k| Arc::ptr_eq(k, side));
            !in_few(&same) && !in_files(Arc::as_ptr(side).addr())
        });
        [volume, side.map(|side| Arc::clone(side) as Owner)]
    }
}

thread_local! {
    /// Empty whenever the thread holds no fence, so its end has none to let
    /// go of, and with no destructor to register its first use allocates nothing
    static KEPT: RefCell<ManuallyDrop<Kept>> = const { RefCell::new(ManuallyDrop::new(Kept::NONE)) };
}

/// The read side of the seal fence
pub struct SealRead<'a> {
    // Let go first: the maps kept go after the lock
    _guard: parking_lot::RwLockReadGuard<'a, ()>,
    /// A read under the fence asks its filter, an UPDATE its setter
    _counted: CountedFence,
}

impl<'a> SealRead<'a> {
    #[inline]
    pub(super) fn of(fence: &'a parking_lot::RwLock<()>) -> Self {
        let guard = fence.read();
        held::enter_fence();
        Self {
            _guard: guard,
            _counted: CountedFence {
                on_this_thread: PhantomData,
            },
        }
    }
}

struct CountedFence {
    on_this_thread: PhantomData<*const ()>,
}

impl Drop for CountedFence {
    #[inline]
    fn drop(&mut self) {
        if held::leave_fence() {
            let_go_kept();
        }
    }
}

#[cold]
#[inline(never)]
fn let_go_kept() {
    #[cfg(any(test, feature = "test-failpoints"))]
    crate::storage::failpoints::volume::kept_maps_let_go();
    let kept = KEPT.with(|kept| std::mem::replace(&mut **kept.borrow_mut(), Kept::NONE));
    #[cfg(any(test, feature = "test-failpoints"))]
    crate::storage::failpoints::volume::kept_until_fence_end(
        kept.few.iter().chain([&kept.taken]).flatten().count(),
        kept.files.as_ref().map_or(0, KeyMap::len),
    );
    drop(kept);
}

/// Room for one more map in the thread's list, made before the locks the map
/// is taken under
#[must_use]
pub(super) struct MapRoom {
    under_fence: bool,
}

impl MapRoom {
    #[inline]
    pub(super) fn make() -> Self {
        let under_fence = held::under_fence();
        if under_fence {
            Self::settle();
        }
        Self { under_fence }
    }

    #[cold]
    #[inline(never)]
    fn settle() {
        let settled = KEPT.with(|kept| kept.borrow_mut().settle());
        drop(settled);
    }

    #[cold]
    #[inline(never)]
    fn keep(map: &SegmentMap) {
        KEPT.with(|kept| {
            let kept = &mut **kept.borrow_mut();
            if !kept.knows(map) {
                debug_assert!(kept.taken.is_none(), "a room is for one map");
                kept.taken = Some(Arc::clone(map));
                held::keep_for_fence_end();
            }
        });
    }
}

impl SegmentManager {
    /// Runs `read` on the live segment map under its lock. An owner of a
    /// volume or its file may leave `read`: under a seal fence the thread
    /// keeps the files, so letting that owner go is never the last of one
    #[inline]
    pub(super) fn with_map<R>(&self, room: MapRoom, read: impl FnOnce(&SegmentMap) -> R) -> R {
        debug_assert_eq!(room.under_fence, held::under_fence());
        let segments = self.segments.read();
        if room.under_fence {
            MapRoom::keep(&segments);
        }
        read(&segments)
    }

    /// The live segment map, taken as `with_map` takes it
    #[inline]
    pub(super) fn map(&self, room: MapRoom) -> SegmentMap {
        self.with_map(room, Arc::clone)
    }
}
