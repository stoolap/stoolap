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
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock};

use super::reader::IndexFile;
use super::{invalid, refused, BYTE_KEY_OVERHEAD, KEY_ENTRY, PAGE_OVERHEAD, POS_ENTRY};

// =============================================================================
// Accounting: three ledgers, pages, builds and directories
// =============================================================================

/// A process-wide ledger of bytes: atomics only, charged before the bytes
/// are allocated and released when their owner drops.
pub struct Ledger {
    charged: AtomicUsize,
    budget: AtomicU64,
    /// The most bytes charged at once since the last reset
    peak: AtomicUsize,
    refused: AtomicU64,
}

/// A ledger's state, for `PRAGMA MEMORY_STATS`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LedgerStats {
    pub budget_bytes: u64,
    pub charged_bytes: usize,
    pub peak_bytes: usize,
    /// Charges refused by `try_charge`
    pub refused: u64,
}

impl Ledger {
    const fn new(budget: u64) -> Self {
        Self {
            charged: AtomicUsize::new(0),
            budget: AtomicU64::new(budget),
            peak: AtomicUsize::new(0),
            refused: AtomicU64::new(0),
        }
    }

    pub fn set_budget_bytes(&self, bytes: u64) {
        self.budget.store(bytes, Ordering::Release);
    }

    pub fn stats(&self) -> LedgerStats {
        LedgerStats {
            budget_bytes: self.budget.load(Ordering::Acquire),
            charged_bytes: self.charged.load(Ordering::Acquire),
            peak_bytes: self.peak.load(Ordering::Acquire),
            refused: self.refused.load(Ordering::Relaxed),
        }
    }

    /// Counts a refusal decided outside `try_charge`, by a share of the
    /// budget a caller keeps to
    pub fn count_refused(&self) {
        self.refused.fetch_add(1, Ordering::Relaxed);
    }

    #[cfg(test)]
    pub fn reset_peak(&self) {
        self.peak
            .store(self.charged.load(Ordering::Acquire), Ordering::Release);
    }

    /// Charges `bytes` whatever the budget: the ledger reports them
    pub fn charge(&'static self, bytes: usize) -> Held {
        let after = self.charged.fetch_add(bytes, Ordering::AcqRel) + bytes;
        self.peak.fetch_max(after, Ordering::AcqRel);
        Held {
            ledger: self,
            bytes,
        }
    }

    /// Charges `bytes` only if the budget takes them, else counts the
    /// refusal; lowering the budget later never revokes what was granted
    pub fn try_charge(&'static self, bytes: usize) -> Option<Held> {
        let budget = self.budget.load(Ordering::Acquire);
        let mut current = self.charged.load(Ordering::Acquire);
        loop {
            if (current + bytes) as u64 > budget {
                self.refused.fetch_add(1, Ordering::Relaxed);
                return None;
            }
            match self.charged.compare_exchange_weak(
                current,
                current + bytes,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    self.peak.fetch_max(current + bytes, Ordering::AcqRel);
                    return Some(Held {
                        ledger: self,
                        bytes,
                    });
                }
                Err(now) => current = now,
            }
        }
    }
}

/// Bytes charged to a ledger, released on drop.
pub struct Held {
    ledger: &'static Ledger,
    bytes: usize,
}

impl Drop for Held {
    fn drop(&mut self) {
        self.ledger.charged.fetch_sub(self.bytes, Ordering::AcqRel);
    }
}

/// The workspaces of the builds in flight: a build is admitted only when
/// its whole workspace fits beside the others', else refused
pub static INDEX_BUILDS: Ledger = Ledger::new(DEFAULT_BUILD_BUDGET_BYTES);

/// The resident directories of every open side file: reported, never
/// refused, since a directory is what makes a file usable at all
pub static INDEX_DIRECTORIES: Ledger = Ledger::new(0);

/// The process-wide ledger of page bytes and the page cache over it. The
/// ledger is atomics; the one lock guards the cache's map and order, and
/// nothing is dropped or reserved while it is held.
pub struct IndexPages {
    charged: AtomicUsize,
    over_budget: AtomicU64,
    budget: AtomicU64,
    cache: Mutex<PageCache>,
    loads: AtomicU64,
    hits: AtomicU64,
    evictions: AtomicU64,
    /// The most bytes charged at once since the last reset: a high-water
    /// mark taken at every charge, not a sample between calls
    peak: AtomicUsize,
    refused: AtomicU64,
}

#[derive(Default)]
struct PageCache {
    pages: HashMap<PageKey, Arc<Page>>,
    order: VecDeque<PageKey>,
}

pub(super) const DEFAULT_BUDGET_BYTES: u64 = 16 * 1024 * 1024;
pub(super) const DEFAULT_BUILD_BUDGET_BYTES: u64 = 64 * 1024 * 1024;

pub static INDEX_PAGES: LazyLock<IndexPages> = LazyLock::new(|| IndexPages {
    charged: AtomicUsize::new(0),
    over_budget: AtomicU64::new(0),
    budget: AtomicU64::new(DEFAULT_BUDGET_BYTES),
    cache: Mutex::new(PageCache::default()),
    loads: AtomicU64::new(0),
    hits: AtomicU64::new(0),
    evictions: AtomicU64::new(0),
    peak: AtomicUsize::new(0),
    refused: AtomicU64::new(0),
});

/// A reservation of bytes in the ledger, released on drop. It grows when
/// its owner's allocation grows.
pub struct Reservation {
    bytes: usize,
}

impl Reservation {
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// Takes over another reservation's bytes, one holder for both
    pub fn absorb(&mut self, mut other: Reservation) {
        self.bytes += other.bytes;
        other.bytes = 0;
    }

    /// Reserves `more` bytes on top, for an owner whose allocation grew
    pub fn grow(&mut self, more: usize) {
        if more == 0 {
            return;
        }
        INDEX_PAGES.charge(more);
        self.bytes += more;
    }
}

impl Drop for Reservation {
    fn drop(&mut self) {
        INDEX_PAGES.charged.fetch_sub(self.bytes, Ordering::AcqRel);
    }
}

/// The ledger's state, for `PRAGMA MEMORY_STATS` and the measurements.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IndexStats {
    pub budget_bytes: u64,
    /// Every byte reserved right now: pages held or cached, directories,
    /// workspaces, raw bytes being parsed
    pub charged_bytes: usize,
    /// Bytes of pages the cache holds (a held page counts here too)
    pub cached_bytes: usize,
    pub cached_pages: usize,
    pub loads: u64,
    pub hits: u64,
    pub evictions: u64,
    /// Reservations granted while the ledger was over budget with nothing
    /// unheld left to evict
    pub over_budget: u64,
    /// The most bytes charged at once since `reset_peak`
    pub peak_bytes: usize,
    /// Reservations refused by `try_reserve`: the budget could not take
    /// them after every unheld page was evicted
    pub refused: u64,
}

impl IndexPages {
    pub fn set_budget_bytes(&self, bytes: u64) {
        self.budget.store(bytes, Ordering::Release);
        self.make_room(0);
    }

    pub fn stats(&self) -> IndexStats {
        let (cached_bytes, cached_pages) = {
            let cache = self.cache.lock();
            (
                cache.pages.values().map(|p| p.bytes).sum(),
                cache.pages.len(),
            )
        };
        IndexStats {
            budget_bytes: self.budget.load(Ordering::Acquire),
            charged_bytes: self.charged.load(Ordering::Acquire),
            cached_bytes,
            cached_pages,
            loads: self.loads.load(Ordering::Relaxed),
            hits: self.hits.load(Ordering::Relaxed),
            evictions: self.evictions.load(Ordering::Relaxed),
            over_budget: self.over_budget.load(Ordering::Relaxed),
            peak_bytes: self.peak.load(Ordering::Acquire),
            refused: self.refused.load(Ordering::Relaxed),
        }
    }

    /// Starts the high-water mark again from what is charged now
    pub fn reset_peak(&self) {
        self.peak
            .store(self.charged.load(Ordering::Acquire), Ordering::Release);
    }

    /// Drops every cached page nobody holds; held pages stay charged.
    pub fn clear(&self) {
        let dropped: Vec<Arc<Page>> = {
            let mut cache = self.cache.lock();
            let PageCache { pages, order } = &mut *cache;
            let mut dropped = Vec::new();
            pages.retain(|_, page| {
                if Arc::strong_count(page) > 1 {
                    true
                } else {
                    dropped.push(Arc::clone(page));
                    false
                }
            });
            order.retain(|k| pages.contains_key(k));
            dropped
        };
        self.evictions
            .fetch_add(dropped.len() as u64, Ordering::Relaxed);
        // Dropped outside the lock: a page's drop releases its reservation
        drop(dropped);
    }

    /// Reserves `bytes` before they are allocated: unheld cached pages are
    /// evicted first while the ledger would go over budget; when nothing
    /// unheld is left the reservation is still granted and counted as over
    /// budget. This is accounting, not admission: nothing is refused here.
    pub fn reserve(&self, bytes: usize) -> Reservation {
        self.make_room(bytes);
        self.charge(bytes);
        Reservation { bytes }
    }

    /// Reserves `bytes` only if the budget takes them after every unheld
    /// page was evicted, else counts the refusal. The read paths reserve
    /// this way: a refused page or window sends the reader to its
    /// fallback, and lowering the budget never revokes a holder.
    pub fn try_reserve(&self, bytes: usize) -> Option<Reservation> {
        self.make_room(bytes);
        let budget = self.budget.load(Ordering::Acquire);
        let mut current = self.charged.load(Ordering::Acquire);
        loop {
            if (current + bytes) as u64 > budget {
                self.refused.fetch_add(1, Ordering::Relaxed);
                return None;
            }
            match self.charged.compare_exchange_weak(
                current,
                current + bytes,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    self.peak.fetch_max(current + bytes, Ordering::AcqRel);
                    return Some(Reservation { bytes });
                }
                Err(now) => current = now,
            }
        }
    }

    fn charge(&self, bytes: usize) {
        let after = self.charged.fetch_add(bytes, Ordering::AcqRel) + bytes;
        self.peak.fetch_max(after, Ordering::AcqRel);
        if after as u64 > self.budget.load(Ordering::Acquire) {
            self.over_budget.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Whether the pages named are cached, or would fit beside what is
    /// charged and a reservation of `reserve` bytes without an eviction:
    /// what a probe of them would cost the cache, before any read. A
    /// missing page counts at its parsed size, and the largest raw page
    /// on top, since a read holds the raw bytes while it parses them
    pub fn admits(
        &self,
        file: &IndexFile,
        identity: u64,
        pages: impl Iterator<Item = (PageKind, usize)>,
        reserve: usize,
    ) -> std::io::Result<bool> {
        let mut parsed = 0usize;
        let mut raw = 0usize;
        let cache = self.cache.lock();
        for (kind, number) in pages {
            let key = PageKey {
                file_id: file.file_id,
                generation: file.directory.generation,
                identity,
                kind,
                number: number as u32,
            };
            if !cache.pages.contains_key(&key) {
                let (_, len, ordered_bytes) =
                    file.directory.page_location(identity, kind, number)?;
                let len = len as usize;
                let entries = len.saturating_sub(PAGE_OVERHEAD);
                parsed += match kind {
                    PageKind::Keys if ordered_bytes => {
                        entries
                            + entries / (BYTE_KEY_OVERHEAD + 1)
                                * (std::mem::size_of::<u32>() + std::mem::size_of::<u64>())
                    }
                    PageKind::Keys => {
                        entries / KEY_ENTRY
                            * (std::mem::size_of::<i64>() + std::mem::size_of::<u64>())
                    }
                    PageKind::Positions => entries / POS_ENTRY * std::mem::size_of::<u32>(),
                };
                raw = raw.max(len);
            }
        }
        drop(cache);
        Ok(
            (self.charged.load(Ordering::Acquire) + parsed + raw + reserve) as u64
                <= self.budget.load(Ordering::Acquire),
        )
    }

    fn make_room(&self, incoming: usize) {
        let budget = self.budget.load(Ordering::Acquire);
        loop {
            if (self.charged.load(Ordering::Acquire) + incoming) as u64 <= budget {
                return;
            }
            // The oldest page nobody holds, dropped outside the lock
            let victim = {
                let mut cache = self.cache.lock();
                let at = cache.order.iter().position(|k| {
                    cache
                        .pages
                        .get(k)
                        .is_some_and(|p| Arc::strong_count(p) == 1)
                });
                let Some(at) = at else {
                    return;
                };
                let key = cache
                    .order
                    .remove(at)
                    .expect("position came from the deque");
                cache.pages.remove(&key)
            };
            self.evictions.fetch_add(1, Ordering::Relaxed);
            drop(victim);
        }
    }

    /// The page `kind`/`number` of the entry for `identity` in `file`, from
    /// the cache or read through the file's handle and checked against its
    /// generation.
    pub fn load(
        &self,
        file: &IndexFile,
        identity: u64,
        kind: PageKind,
        number: usize,
    ) -> std::io::Result<Arc<Page>> {
        let key = PageKey {
            file_id: file.file_id,
            generation: file.directory.generation,
            identity,
            kind,
            number: number as u32,
        };
        {
            let mut cache = self.cache.lock();
            if let Some(page) = cache.pages.get(&key) {
                self.hits.fetch_add(1, Ordering::Relaxed);
                let page = Arc::clone(page);
                if let Some(at) = cache.order.iter().position(|k| *k == key) {
                    cache.order.remove(at);
                    cache.order.push_back(key);
                }
                return Ok(page);
            }
        }
        let (offset, len, ordered_bytes) = file.directory.page_location(identity, kind, number)?;
        let page = Arc::new(Page::read(file, kind, ordered_bytes, offset, len)?);
        self.loads.fetch_add(1, Ordering::Relaxed);
        let replaced = {
            let mut cache = self.cache.lock();
            if let Some(existing) = cache.pages.get(&key) {
                // Another reader loaded it meanwhile; ours goes, and its
                // reservation with it, outside the lock
                Err(Arc::clone(existing))
            } else {
                cache.pages.insert(key, Arc::clone(&page));
                cache.order.push_back(key);
                Ok(())
            }
        };
        match replaced {
            Ok(()) => Ok(page),
            Err(existing) => {
                drop(page);
                Ok(existing)
            }
        }
    }
}

// =============================================================================
// Pages
// =============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PageKind {
    Keys,
    Positions,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct PageKey {
    file_id: u64,
    generation: u64,
    identity: u64,
    kind: PageKind,
    number: u32,
}

/// One page as parsed from the file. The reservation it carries is the
/// capacity of its vectors, released when the last holder drops it.
pub struct Page {
    content: PageContent,
    bytes: usize,
    _reservation: Reservation,
}

pub enum PageContent {
    /// Keys in order, and for each the position index it ends at
    Keys {
        keys: Vec<i64>,
        ends: Vec<u64>,
    },
    /// Ordered-bytes keys in order, their bytes back to back from `starts`,
    /// and for each the position index it ends at
    ByteKeys {
        data: Vec<u8>,
        starts: Vec<u32>,
        ends: Vec<u64>,
    },
    Positions(Vec<u32>),
}

/// Key `i` of an ordered-bytes key page
pub(super) fn byte_key<'a>(data: &'a [u8], starts: &[u32], i: usize) -> &'a [u8] {
    let end = starts.get(i + 1).map_or(data.len(), |&s| s as usize);
    &data[starts[i] as usize..end]
}

/// Parses ordered-bytes key page entries into the buffers given, checking
/// that they fill the page and ascend
pub(super) fn parse_byte_keys(
    n: usize,
    entries: &[u8],
    data: &mut Vec<u8>,
    starts: &mut Vec<u32>,
    ends: &mut Vec<u64>,
) -> std::io::Result<()> {
    data.clear();
    starts.clear();
    ends.clear();
    let mut at = 0usize;
    for _ in 0..n {
        let len = entries
            .get(at..at + 2)
            .map(|b| u16::from_le_bytes([b[0], b[1]]) as usize)
            .ok_or_else(|| invalid("key page shorter than its count"))?;
        let key = entries
            .get(at + 2..at + 2 + len)
            .ok_or_else(|| invalid("key page shorter than its count"))?;
        let end = entries
            .get(at + 2 + len..at + BYTE_KEY_OVERHEAD + len)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as u64)
            .ok_or_else(|| invalid("key page shorter than its count"))?;
        starts.push(data.len() as u32);
        data.extend_from_slice(key);
        ends.push(end);
        at += BYTE_KEY_OVERHEAD + len;
    }
    if at != entries.len() {
        return Err(invalid("key page length does not match its count"));
    }
    let ascending = (1..n).all(|i| {
        byte_key(data, starts, i - 1) < byte_key(data, starts, i) && ends[i - 1] < ends[i]
    });
    if !ascending {
        return Err(invalid("key page is not in order"));
    }
    Ok(())
}

/// A page's entry count and entries once its length and checksum hold
pub(super) fn verified_entries(raw: &[u8]) -> std::io::Result<(usize, &[u8])> {
    if raw.len() < PAGE_OVERHEAD {
        return Err(invalid("page shorter than its header"));
    }
    let body = &raw[..raw.len() - 4];
    let stored = u32::from_le_bytes(raw[raw.len() - 4..].try_into().expect("4 bytes"));
    if crc32fast::hash(body) != stored {
        return Err(invalid("page checksum mismatch"));
    }
    let n = u32::from_le_bytes(body[..4].try_into().expect("4 bytes")) as usize;
    Ok((n, &body[4..]))
}

impl Page {
    /// Reads and parses one page: the raw bytes are reserved for the read
    /// and released after the parse; the parsed vectors are reserved at
    /// their capacity before they are allocated and stay with the page.
    fn read(
        file: &IndexFile,
        kind: PageKind,
        ordered_bytes: bool,
        offset: u64,
        len: u32,
    ) -> std::io::Result<Self> {
        let raw_reservation = INDEX_PAGES
            .try_reserve(len as usize)
            .ok_or_else(|| refused("a page's raw bytes"))?;
        let raw = file.read_page(offset, len)?;
        let (n, entries) = verified_entries(&raw)?;
        let (content, bytes, reservation) = match kind {
            PageKind::Keys if ordered_bytes => {
                let bytes =
                    entries.len() + n * (std::mem::size_of::<u32>() + std::mem::size_of::<u64>());
                let reservation = INDEX_PAGES
                    .try_reserve(bytes)
                    .ok_or_else(|| refused("a key page"))?;
                let mut data = Vec::with_capacity(entries.len());
                let mut starts = Vec::with_capacity(n);
                let mut ends = Vec::with_capacity(n);
                parse_byte_keys(n, entries, &mut data, &mut starts, &mut ends)?;
                (
                    PageContent::ByteKeys { data, starts, ends },
                    bytes,
                    reservation,
                )
            }
            PageKind::Keys => {
                if entries.len() != n * KEY_ENTRY {
                    return Err(invalid("key page length does not match its count"));
                }
                let bytes = n * (std::mem::size_of::<i64>() + std::mem::size_of::<u64>());
                let reservation = INDEX_PAGES
                    .try_reserve(bytes)
                    .ok_or_else(|| refused("a key page"))?;
                let mut keys = Vec::with_capacity(n);
                let mut ends = Vec::with_capacity(n);
                for entry in entries.as_chunks::<KEY_ENTRY>().0 {
                    keys.push(i64::from_le_bytes(entry[..8].try_into().expect("8 bytes")));
                    ends.push(u32::from_le_bytes(entry[8..].try_into().expect("4 bytes")) as u64);
                }
                if keys.windows(2).any(|w| w[0] >= w[1]) || ends.windows(2).any(|w| w[0] >= w[1]) {
                    return Err(invalid("key page is not in order"));
                }
                (PageContent::Keys { keys, ends }, bytes, reservation)
            }
            PageKind::Positions => {
                if entries.len() != n * POS_ENTRY {
                    return Err(invalid("position page length does not match its count"));
                }
                let bytes = n * std::mem::size_of::<u32>();
                let reservation = INDEX_PAGES
                    .try_reserve(bytes)
                    .ok_or_else(|| refused("a position page"))?;
                let mut positions = Vec::with_capacity(n);
                positions.extend(
                    entries
                        .as_chunks::<POS_ENTRY>()
                        .0
                        .iter()
                        .map(|e| u32::from_le_bytes(*e)),
                );
                (PageContent::Positions(positions), bytes, reservation)
            }
        };
        drop(raw);
        drop(raw_reservation);
        Ok(Self {
            content,
            bytes,
            _reservation: reservation,
        })
    }

    pub fn content(&self) -> &PageContent {
        &self.content
    }

    /// The capacity the page's vectors hold, as charged
    #[cfg(test)]
    pub fn bytes(&self) -> usize {
        self.bytes
    }
}
