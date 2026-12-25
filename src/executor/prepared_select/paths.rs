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

#[cfg(any(feature = "parallel", test, feature = "test-failpoints"))]
pub(crate) use crate::storage::scan_path::ScanPath;

/// What a planned key read reads its rows by
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum KeyReadBy {
    Pk,
    Unique,
    /// A non-unique index of the key's column alone
    Index,
}

/// Every path that reads a statement's rows by the keys or row ids it
/// names instead of a scan. Each notes, under test-failpoints, that it read
/// them, for the equivalence test against recorded answers, and for an
/// EXPLAIN ANALYZE run
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum KeyReadPath {
    /// A planned statement's row read by its primary key
    PkGet,
    /// A planned statement's row read by a unique index
    UniqueGet,
    /// The rows an IN list on the primary key names, read by its members
    KeyMembers,
    /// The rows a WHERE names by `_rowid_`, read by their ids
    RowIds,
    /// A subquery block's row read by its primary key equality, as rows
    BlockPointRows,
    /// A subquery block's row read by its primary key equality, as a value
    BlockPointValue,
    /// A planned statement's rows read by a non-unique index
    IndexGet,
}

impl KeyReadPath {
    #[inline]
    pub(crate) fn taken(self) {
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::key_read_path_taken(self as usize);
        super::path_trace::note("key_read", self.name());
    }

    pub(crate) const fn name(self) -> &'static str {
        match self {
            KeyReadPath::PkGet => "pk_get",
            KeyReadPath::UniqueGet => "unique_get",
            KeyReadPath::KeyMembers => "key_members",
            KeyReadPath::RowIds => "row_ids",
            KeyReadPath::BlockPointRows => "block_point_rows",
            KeyReadPath::BlockPointValue => "block_point_value",
            KeyReadPath::IndexGet => "index_get",
        }
    }
}

#[cfg(any(test, feature = "test-failpoints"))]
impl KeyReadPath {
    pub(crate) const ALL: [KeyReadPath; 7] = [
        KeyReadPath::PkGet,
        KeyReadPath::UniqueGet,
        KeyReadPath::KeyMembers,
        KeyReadPath::RowIds,
        KeyReadPath::BlockPointRows,
        KeyReadPath::BlockPointValue,
        KeyReadPath::IndexGet,
    ];
}
