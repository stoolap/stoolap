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

//! Test failpoints for I/O errors and deterministic reader/writer rendezvous.
//! Flags and hooks are enabled by unit tests or the `test-failpoints` feature.
//! Normal builds without that feature compile out the failpoints and their calls.

use crate::common::failpoints::ResetGuard;
use crate::storage::failpoints::reset_storage;

pub use crate::common::failpoints::*;
pub use crate::executor::failpoints::*;
pub use crate::expr::failpoints::*;
pub use crate::functions::failpoints::*;
pub use crate::planner::failpoints::*;
pub use crate::storage::failpoints::{mvcc::*, persistence::*, volume::*};

/// Reset deadlines, persistence, MVCC, volume and executor state in that order;
/// the `Drop` of a cleared callback must not arm a failpoint.
pub fn reset_all() {
    reset_storage();
    reset_executor();
}

/// Serializes failpoint tests and calls [`reset_all`] on entry and on drop.
pub struct FailpointGuard {
    _guard: ResetGuard,
}

impl FailpointGuard {
    pub fn new() -> Self {
        Self {
            _guard: ResetGuard::new(reset_all),
        }
    }
}

impl Default for FailpointGuard {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_public_guard_resets_deadlines_storage_and_executor_hooks() {
        let guard = FailpointGuard::new();
        pass_deadline_checks_here();
        before_wal_sync(|| panic!("WAL hook survived guard drop"));
        after_version_root(|| panic!("MVCC hook survived guard drop"));
        after_as_of_hot_read(|| panic!("volume hook survived guard drop"));
        after_analyze_rows_collected(|| panic!("executor hook survived guard drop"));
        drop(guard);

        assert!(
            !deadline_override_is_set_here(),
            "deadline survived guard drop"
        );
        wal_sync_starting();
        version_root_captured();
        as_of_hot_read();
        analyze_rows_collected();
    }
}
