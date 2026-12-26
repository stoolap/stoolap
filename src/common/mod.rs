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

//! Common utilities for Stoolap
//!
//! This module contains shared utilities used throughout the database:
//!
//! - [`version`](mod@version) - Version information and constants
//! - [`maps`] - Fast hash maps for integer keys
//! - [`compact_vec`] - 16-byte vector optimized for Row storage
//! - [`compact_arc`] - Memory-efficient Arc without weak reference support

pub mod compact_arc;
pub mod compact_vec;
pub mod cow_btree;
pub(crate) mod deadline;
#[cfg(any(test, feature = "test-failpoints"))]
pub(crate) mod failpoints;
pub mod hash;
pub mod i64_map;
pub mod maps;
pub(crate) mod names;
pub(crate) mod path_trace;
pub mod smart_string;
pub mod time_compat;
pub mod version;

// Re-export main types for convenience
pub use compact_arc::{CompactArc, CompactArcDrop};
pub use compact_vec::CompactVec;
pub use cow_btree::{CowBTree, LeafCursor};
pub use hash::KeyHasher;
pub use i64_map::{I64Map, I64Set};
pub use maps::{
    new_cow_btree_map, new_i64_map, new_i64_map_with_capacity, CowBTreeMap, HashedMap, HashedSet,
    KeyMap, KeySet, KeyState, StringMap, StringSet,
};
pub use smart_string::SmartString;
pub use version::{version, version_info, BUILD_TIME, GIT_COMMIT, MAJOR, MINOR, PATCH};

#[cfg(test)]
mod integration_tests {
    use super::*;

    #[test]
    fn test_version_constants() {
        // Ensure version is accessible
        let v = version();
        assert!(!v.is_empty());

        let info = version_info();
        assert!(info.contains("stoolap"));
    }
}
