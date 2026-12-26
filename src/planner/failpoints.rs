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

thread_local! {
    /// Scans zone maps pruned on this thread
    static ZONE_MAP_PRUNES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Scans zone maps pruned on this thread, so far
pub fn zone_map_prunes() -> usize {
    ZONE_MAP_PRUNES.with(|prunes| prunes.get())
}

pub(crate) fn zone_map_pruned() {
    ZONE_MAP_PRUNES.with(|prunes| prunes.set(prunes.get() + 1));
}

thread_local! {
    static ESTIMATE_IN_KEYS_READ: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// IN list keys this thread's join side estimates read to count, so far
pub fn estimate_in_keys_read() -> usize {
    ESTIMATE_IN_KEYS_READ.with(std::cell::Cell::get)
}

pub(crate) fn estimate_in_key_read() {
    ESTIMATE_IN_KEYS_READ.with(|n| n.set(n.get() + 1));
}
