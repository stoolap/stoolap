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

use crate::common::failpoints::keep_deadlines;

pub(crate) mod mvcc;
pub(crate) mod persistence;
pub(crate) mod volume;

pub(crate) fn reset_storage() {
    keep_deadlines();
    persistence::reset();
    mvcc::reset();
    volume::reset();
}

#[cfg(test)]
pub(crate) fn guard() -> crate::common::failpoints::ResetGuard {
    crate::common::failpoints::ResetGuard::new(reset_storage)
}

#[cfg(test)]
mod tests {
    use super::{guard, mvcc, persistence, volume};
    use crate::common::failpoints::{deadline_override_is_set_here, pass_deadline_checks_here};

    #[test]
    fn the_storage_guard_resets_deadlines_and_storage_hooks() {
        pass_deadline_checks_here();
        persistence::before_wal_sync(|| panic!("WAL hook survived guard entry"));
        mvcc::after_version_root(|| panic!("MVCC hook survived guard entry"));
        volume::after_as_of_hot_read(|| panic!("volume hook survived guard entry"));
        let guard = guard();
        assert!(
            !deadline_override_is_set_here(),
            "deadline survived guard entry"
        );
        persistence::wal_sync_starting();
        mvcc::version_root_captured();
        volume::as_of_hot_read();

        pass_deadline_checks_here();
        persistence::before_wal_sync(|| panic!("WAL hook survived guard drop"));
        mvcc::after_version_root(|| panic!("MVCC hook survived guard drop"));
        volume::after_as_of_hot_read(|| panic!("volume hook survived guard drop"));
        drop(guard);
        assert!(
            !deadline_override_is_set_here(),
            "deadline survived guard drop"
        );
        persistence::wal_sync_starting();
        mvcc::version_root_captured();
        volume::as_of_hot_read();
    }

    #[test]
    fn the_storage_guard_resets_the_row_order_hook() {
        let guard = guard();
        volume::when_row_order_is_asked(|| panic!("row order hook survived guard drop"));
        drop(guard);
        volume::row_order_asked();
    }
}
