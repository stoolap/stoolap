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

//! The read side of a table's seal fence. A segment map a thread takes while
//! it holds one, of any table, is kept until it let go of the outermost: the
//! last holder of a retired volume removes its file, and a seal waits
//! meanwhile.

use std::cell::RefCell;
use std::marker::PhantomData;
use std::mem::ManuallyDrop;
use std::sync::Arc;

use super::{ColdSegment, SegmentManager};
use crate::common::KeyMap;
use crate::storage::held;

type SegmentMap = Arc<KeyMap<u64, ColdSegment>>;

/// The maps kept inline, for a thread that takes few to allocate nothing
const FEW: usize = 4;

/// The segment maps this thread took under a seal fence, each once
struct Kept {
    few: [Option<SegmentMap>; FEW],
    more: Vec<SegmentMap>,
}

impl Kept {
    const NONE: Self = Self {
        few: [const { None }; FEW],
        more: Vec::new(),
    };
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
            Self::reserve();
        }
        Self { under_fence }
    }

    #[cold]
    #[inline(never)]
    fn reserve() {
        KEPT.with(|kept| {
            let mut kept = kept.borrow_mut();
            if kept.few.iter().all(Option::is_some) {
                kept.more.reserve(1);
            }
        });
    }

    #[cold]
    #[inline(never)]
    fn keep(map: &SegmentMap) {
        KEPT.with(|kept| {
            let kept = &mut **kept.borrow_mut();
            let mut held = kept.few.iter().flatten().chain(&kept.more);
            if held.any(|held| Arc::ptr_eq(held, map)) {
                return;
            }
            match kept.few.iter_mut().find(|slot| slot.is_none()) {
                Some(slot) => *slot = Some(Arc::clone(map)),
                None => kept.more.push(Arc::clone(map)),
            }
            held::keep_for_fence_end();
            #[cfg(any(test, feature = "test-failpoints"))]
            crate::storage::failpoints::volume::map_kept();
        });
    }
}

impl SegmentManager {
    /// Runs `read` on the live segment map under its lock. An owner of a
    /// volume or its file may leave `read`: under a seal fence the thread
    /// keeps the map, so letting that owner go is never the last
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
