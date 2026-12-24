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

use parking_lot::Mutex;

use crate::common::{new_i64_map_with_capacity, I64Map};

use super::{VersionList, WriteSetEntry};

// ============================================================================
// HashMap Pool for TransactionVersionStore
// ============================================================================
//
// Pools recycled HashMaps to avoid allocation overhead when creating many
// short-lived transactions. Each auto-commit INSERT creates a transaction,
// and without pooling, this causes ~5.5KB allocation per INSERT.
//
// With pooling, maps are returned to the pool on Drop and reused by the next
// transaction, reducing allocation churn by ~99% for bulk insert workloads.

/// Maximum number of maps to keep in each pool.
/// Prevents unbounded memory growth while allowing reasonable reuse.
pub(super) const MAP_POOL_MAX_SIZE: usize = 64;

/// The most slots a map may hold to go back to a pool: a larger one, grown
/// by a large transaction, is freed when it ends
const POOLED_MAP_MAX_SLOTS: usize = 256;

/// Global pool for VersionList maps (local_versions in TransactionVersionStore)
static VERSION_LIST_MAP_POOL: Mutex<Vec<I64Map<VersionList>>> = Mutex::new(Vec::new());

/// Global pool for WriteSetEntry maps (write_set in TransactionVersionStore)
static WRITE_SET_MAP_POOL: Mutex<Vec<I64Map<WriteSetEntry>>> = Mutex::new(Vec::new());

/// Get a VersionList map from pool or create a new one
#[inline]
pub(super) fn get_version_list_map() -> I64Map<VersionList> {
    match VERSION_LIST_MAP_POOL.lock().pop() {
        Some(map) => map,
        _ => new_i64_map_with_capacity(TX_VERSION_MAP_INITIAL_CAPACITY),
    }
}

/// Get a WriteSetEntry map from pool or create a new one
#[inline]
pub(super) fn get_write_set_map() -> I64Map<WriteSetEntry> {
    match WRITE_SET_MAP_POOL.lock().pop() {
        Some(map) => map,
        _ => new_i64_map_with_capacity(TX_VERSION_MAP_INITIAL_CAPACITY),
    }
}

/// Puts `map` back in `pool`, emptied, unless it is larger than a pooled
/// map may be or the pool is full; then it is freed
#[inline]
pub(super) fn pool_map<V>(pool: &Mutex<Vec<I64Map<V>>>, mut map: I64Map<V>) {
    if map.capacity() > POOLED_MAP_MAX_SLOTS {
        return;
    }
    map.clear();
    let mut pool = pool.lock();
    if pool.len() < MAP_POOL_MAX_SIZE {
        pool.push(map);
    }
}

/// Return a VersionList map to the pool for reuse
#[inline]
pub(super) fn return_version_list_map(map: I64Map<VersionList>) {
    pool_map(&VERSION_LIST_MAP_POOL, map);
}

/// Return a WriteSetEntry map to the pool for reuse
#[inline]
pub(super) fn return_write_set_map(map: I64Map<WriteSetEntry>) {
    pool_map(&WRITE_SET_MAP_POOL, map);
}

/// Clear the transaction version map pools.
/// Call this when dropping the database to release pooled memory.
pub fn clear_version_map_pools() {
    VERSION_LIST_MAP_POOL.lock().clear();
    WRITE_SET_MAP_POOL.lock().clear();
}

/// Capacity hint for transaction version maps - used by pool functions
const TX_VERSION_MAP_INITIAL_CAPACITY: usize = 16;
