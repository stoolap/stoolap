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
use crate::core::{DataType, RowVec, Value};
use std::sync::atomic::AtomicI64;

mod aggregate;
mod commit;
mod history;
mod keys;
mod read;
mod seal;
mod store;
mod write;

/// Simple visibility checker for testing
struct TestVisibilityChecker {
    current_seq: AtomicI64,
}

impl TestVisibilityChecker {
    fn new() -> Self {
        Self {
            current_seq: AtomicI64::new(0),
        }
    }
}

impl VisibilityChecker for TestVisibilityChecker {
    fn is_visible(&self, version_txn_id: i64, viewing_txn_id: i64) -> bool {
        // Simple rule: a version is visible if it was created by a transaction
        // with a lower or equal ID (simplified for testing)
        version_txn_id <= viewing_txn_id
    }

    fn get_current_sequence(&self) -> i64 {
        self.current_seq.fetch_add(1, Ordering::AcqRel)
    }
}

/// A visibility checker that does not force snapshot isolation, so the
/// arena-backed grouped aggregation path is reachable.
struct ReadCommittedChecker;

impl VisibilityChecker for ReadCommittedChecker {
    fn is_visible(&self, version_txn_id: i64, viewing_txn_id: i64) -> bool {
        version_txn_id <= viewing_txn_id
    }

    fn get_current_sequence(&self) -> i64 {
        0
    }

    fn needs_snapshot_isolation(&self, _txn_id: i64) -> bool {
        false
    }
}

use crate::core::SchemaBuilder;

fn test_schema() -> Schema {
    SchemaBuilder::new("test_table").build()
}
