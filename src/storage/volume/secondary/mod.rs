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

//! A paged secondary index over the keyed columns of a sealed volume.
//!
//! The side file holds, per index entry, the distinct keys in order and
//! for each key the ascending row positions that hold it, in pages bounded
//! in bytes: a key page carries keys with the position index each key ends
//! at, a position page carries positions. A small directory names the pages
//! and stays resident with the volume; pages are read on demand into a
//! process-wide cache with a byte budget.
//!
//! Every allocation the index makes is charged to one ledger before it is
//! made, at the capacity it takes, and released when its last owner lets
//! go: a directory for its file's life, a page for as long as any holder
//! keeps it, the raw bytes of a page or a directory while they are parsed,
//! a build's sort run, page buffers, output buffer and merge readers, and a
//! cursor's window. The ledger is accounting with best-effort eviction: a
//! reservation that finds nothing unheld to evict is still granted and
//! counted as over budget. Admission, the rule that refuses or delays an
//! allocation the budget cannot take, is not here; it is a prerequisite of
//! the query integration and is decided there.
//!
//! Layout of `vol_<id>.sidx`:
//!
//! ```text
//! [magic "STSX"][version u32][generation u64]        16 bytes
//! pages, each [n u32][entries][crc32 u32]
//! directory: [entry count u32] then per entry
//!   [identity u64][kind u8][outcome u8][component count u32]
//!   per component [physical column u32][domain u8]
//!   [n_keys u64][n_positions u64][key pages u32][pos pages u32]
//!   key pages: [first_key i64][last_key i64][offset u64][len u32][key_start u64][pos_start u64]
//!   pos pages: [offset u64][len u32][pos_start u64]
//!   heavy keys: [count u8] then [key i64][positions u64] by key
//!   (version 5 and 4 entries open with [col u32][key tag u8][identity u64]
//!   instead; version 4 has no heavy keys)
//! footer: [directory offset u64][directory len u32][directory crc32 u32][magic]
//! ```
//!
//! The generation in the header is immutable for the file; a page read
//! checks it, and a cache key carries it, so a file replaced under a
//! reader never mixes the reader's directory with the new file's pages.

mod builder;
mod directory;
mod lifecycle;
mod pages;
mod reader;
mod scan;

use super::{column, side_index, writer};

pub use builder::{
    build_side_file, build_side_file_with, least_workspace, metadata_allowance, BuildReport,
    BytesInput, ColumnInput, KeySource, NextKey, COLUMN_SLOT_BYTES, MAX_FAN_IN, MERGE_READ_BYTES,
    MIN_WORKSPACE_BYTES,
};
#[cfg(any(test, feature = "test-failpoints"))]
pub use directory::rewrite_as_legacy;
pub use directory::{
    BytePageMeta, BytePages, ColumnDirectory, Directory, KeyPageMeta, PosPageMeta,
};
pub use lifecycle::{
    advances, build_side_for, covers_all, discard_side, next_generation, retire_side_of,
    serves_all, side_path, side_path_for, side_stem, stage_side_for, still_covers, workspace_for,
    SideBuild, SideFiles, StagedSide, BUILDS_FAILED, SIDES_DISCARDED,
};
pub use pages::{
    Held, IndexPages, IndexStats, Ledger, LedgerStats, Page, PageContent, PageKind, Reservation,
    INDEX_BUILDS, INDEX_DIRECTORIES, INDEX_PAGES,
};
#[cfg(test)]
pub use reader::Cursor;
pub use reader::{IndexFile, KeyBuffer, Reader, ReaderSpace};
pub(crate) use scan::HeldReads;
pub use scan::{reader_bytes, ReadCounters, SidePlan, SideWalk, READS, SIDE_WINDOW};

const MAGIC: [u8; 4] = *b"STSX";
/// Version 6 records each entry's key kind, outcome and components with
/// their domains. Version 5 files are still read, and version 4 files
/// without their heavy keys
const VERSION: u32 = 6;
const VERSION_WITH_HEAVY_KEYS: u32 = 5;
const VERSION_WITHOUT_HEAVY_KEYS: u32 = 4;
const KEY_I64: u8 = 1;
/// A key holding more than one in this many of a volume's rows is read by
/// a scan rather than its side file
pub const SCAN_SHARE: u64 = 20;
/// The heavy keys a column lists at most: more than one in `SCAN_SHARE`
/// of its positions each, so fewer than `SCAN_SHARE` of them fit
const HEAVY_SLOTS: usize = SCAN_SHARE as usize;
/// A heavy key and its count in the directory
const HEAVY_ENTRY: usize = 16;
const HEADER_LEN: u64 = 16;
const FOOTER_LEN: u64 = 20;
const KEY_DIR_ENTRY: usize = 44;
const POS_DIR_ENTRY: usize = 20;
/// A version 4 or 5 entry before its pages
const COLUMN_ENTRY: usize = 37;
/// A version 6 entry's identity, kind, outcome and component count, each
/// component, and its key and page counts
const ENTRY_HEAD: usize = 14;
const COMPONENT_ENTRY: usize = 5;
const ENTRY_COUNTS: usize = 24;
/// An ordered-bytes key page's entry less its two boundaries' bytes
const BYTE_DIR_ENTRY: usize = 32;
pub const SIDE_EXT: &str = "sidx";

/// The byte bound of one page, header and checksum included.
pub const PAGE_BYTES: usize = 32 * 1024;
const PAGE_OVERHEAD: usize = 8;
/// A key and the position index it ends at, which fits u32 since a
/// volume's positions do
const KEY_ENTRY: usize = 12;
const POS_ENTRY: usize = 4;
/// Keys one key page holds at most, and positions one position page holds
pub const KEYS_PER_PAGE: usize = (PAGE_BYTES - PAGE_OVERHEAD) / KEY_ENTRY;
/// Ordered-bytes keys one key page holds at most, each a byte at least
const BYTE_KEYS_PER_PAGE: usize = (PAGE_BYTES - PAGE_OVERHEAD) / (BYTE_KEY_OVERHEAD + 1);
pub const POSITIONS_PER_PAGE: usize = (PAGE_BYTES - PAGE_OVERHEAD) / POS_ENTRY;

fn invalid(msg: &str) -> std::io::Error {
    std::io::Error::new(
        std::io::ErrorKind::InvalidData,
        format!("side index: {msg}"),
    )
}

/// The error a refused reservation gives; `is_refused` names it. A caller
/// answers it with its fallback, not as a failure.
fn refused(what: &str) -> std::io::Error {
    std::io::Error::new(
        std::io::ErrorKind::WouldBlock,
        format!("side index: the budget refused {what}"),
    )
}

/// Whether an error is a budget's refusal
pub fn is_refused(error: &std::io::Error) -> bool {
    error.kind() == std::io::ErrorKind::WouldBlock
}

/// The bytes one ordered-bytes key page entry takes besides its key: the
/// key's length and the position index it ends at
const BYTE_KEY_OVERHEAD: usize = 6;
/// The longest ordered-bytes key a key page holds
pub(crate) const MAX_BYTE_KEY: usize = PAGE_BYTES - PAGE_OVERHEAD - BYTE_KEY_OVERHEAD;
/// What a key buffer holds at most: a TEXT is pushed only when its unescaped
/// bytes fit `MAX_BYTE_KEY`, and escaping at most doubles them
pub(crate) const KEY_BUFFER_BYTES: usize = 2 * PAGE_BYTES;

#[cfg(test)]
pub(super) mod tests;
