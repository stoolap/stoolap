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

use std::sync::Arc;

use crate::core::Result;

use super::FrozenVolume;

/// A volume file as every store that reads it shares it: the path a read
/// opens, which a table rename moves under every holder, and whether the
/// file is to be removed once the last holder lets go. One per file in
/// the process, so a volume reloaded into a new store shares the file
/// with the readers still holding the old one
pub struct VolumeFile {
    pub(super) id: u64,
    path: parking_lot::RwLock<std::path::PathBuf>,
    retired: std::sync::atomic::AtomicBool,
    loaded: parking_lot::Mutex<std::sync::Weak<FrozenVolume>>,
    /// A descriptor kept for block reads while the file is among the
    /// `KEPT_READERS` read most recently
    reader: parking_lot::Mutex<Option<Arc<std::fs::File>>>,
    /// `READ_CLOCK` at the file's last block read
    last_read: std::sync::atomic::AtomicU64,
    /// Set when the file was read as V4, which compaction rewrites as V5
    v4: std::sync::atomic::AtomicBool,
}

/// The files holding a kept descriptor
static OPEN_READERS: parking_lot::Mutex<Vec<std::sync::Weak<VolumeFile>>> =
    parking_lot::Mutex::new(Vec::new());

/// Counts block reads, the age by which a descriptor is given up
static READ_CLOCK: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Descriptors kept across block reads, process-wide
const KEPT_READERS: usize = 64;

/// Room for every listed file while one is chosen to give up, a size
/// `SmallVec` takes
const UPGRADED_ON_STACK: usize = 96;
const _: () = assert!(KEPT_READERS < UPGRADED_ON_STACK);

static NEXT_FILE_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// The files of the process by path, and where a file whose last holder
/// is letting go is now, by the file's id
#[derive(Default)]
pub(super) struct VolumeFiles {
    pub(super) files:
        std::collections::HashMap<std::path::PathBuf, (u64, std::sync::Weak<VolumeFile>)>,
    pub(super) letting_go: std::collections::HashMap<u64, std::path::PathBuf>,
}

pub(super) static VOLUME_FILES: std::sync::LazyLock<parking_lot::Mutex<VolumeFiles>> =
    std::sync::LazyLock::new(|| parking_lot::Mutex::new(VolumeFiles::default()));
static FILE_CLEANED: parking_lot::Condvar = parking_lot::Condvar::new();

impl VolumeFile {
    /// The handle of the file at `path`, the one every holder shares
    pub fn shared(path: &std::path::Path) -> Arc<VolumeFile> {
        Self::shared_in(path, &mut VOLUME_FILES.lock())
    }

    pub(super) fn shared_in(
        path: &std::path::Path,
        registry: &mut parking_lot::MutexGuard<'_, VolumeFiles>,
    ) -> Arc<VolumeFile> {
        while let Some((_, weak)) = registry.files.get(path) {
            if let Some(file) = weak.upgrade() {
                return file;
            }
            FILE_CLEANED.wait(registry);
        }
        let file = Arc::new(VolumeFile {
            id: NEXT_FILE_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            path: parking_lot::RwLock::new(path.to_path_buf()),
            retired: std::sync::atomic::AtomicBool::new(false),
            loaded: parking_lot::Mutex::new(std::sync::Weak::new()),
            reader: parking_lot::Mutex::new(None),
            last_read: std::sync::atomic::AtomicU64::new(0),
            v4: std::sync::atomic::AtomicBool::new(false),
        });
        registry
            .files
            .insert(path.to_path_buf(), (file.id, Arc::downgrade(&file)));
        file
    }

    /// Where the file is now
    pub fn path(&self) -> std::path::PathBuf {
        self.path.read().clone()
    }

    pub(crate) fn mark_v4(&self) {
        self.v4.store(true, std::sync::atomic::Ordering::Relaxed);
    }

    /// Whether the file was read as V4
    pub fn is_v4(&self) -> bool {
        self.v4.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Removes the file once the last holder lets go
    pub fn retire(&self) {
        self.retired
            .store(true, std::sync::atomic::Ordering::Release);
    }

    pub(crate) fn retire_path(path: &std::path::Path) -> std::io::Result<()> {
        let mut registry = VOLUME_FILES.lock();
        while let Some((_, weak)) = registry.files.get(path) {
            if let Some(file) = weak.upgrade() {
                file.retire();
                drop(registry);
                drop(file);
                return Ok(());
            }
            FILE_CLEANED.wait(&mut registry);
        }
        std::fs::remove_file(path)
    }

    pub(crate) fn load(self: &Arc<Self>) -> Result<Arc<FrozenVolume>> {
        let mut loaded = self.loaded.lock();
        if let Some(volume) = loaded.upgrade() {
            return Ok(volume);
        }
        #[cfg(any(test, feature = "test-failpoints"))]
        crate::storage::failpoints::volume::volume_file_read();
        let volume = Arc::new(super::io::read_volume_from_handle(self)?);
        // Counted where the file is read, so the reads sharing one load count it once
        super::secondary::READS.count_held_reload();
        *loaded = Arc::downgrade(&volume);
        Ok(volume)
    }

    pub(crate) fn remember(&self, volume: &Arc<FrozenVolume>) {
        if !volume.is_cold() {
            *self.loaded.lock() = Arc::downgrade(volume);
        }
    }

    /// Opens the file at the path it is now, holding the path lock across
    /// the open so a rename cannot land between the two
    pub(in crate::storage::volume) fn open(&self) -> std::io::Result<std::fs::File> {
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::volume::volume_file_opened();
        std::fs::File::open(&*self.path.read())
    }

    /// A descriptor for block reads, kept while the file is among the
    /// `KEPT_READERS` read most recently; a rename or a retire leaves an
    /// open descriptor reading the same file
    pub(in crate::storage::volume) fn block_reader(
        self: &Arc<Self>,
    ) -> std::io::Result<Arc<std::fs::File>> {
        use std::sync::atomic::Ordering;
        let now = READ_CLOCK.fetch_add(1, Ordering::Relaxed);
        self.last_read.store(now, Ordering::Relaxed);
        if let Some(file) = &*self.reader.lock() {
            return Ok(Arc::clone(file));
        }
        // Files upgraded below go after every lock (a last drop takes the
        // registry a move holds); at most `KEPT_READERS + 1`, on the stack
        let mut upgraded: smallvec::SmallVec<[Arc<VolumeFile>; UPGRADED_ON_STACK]> =
            smallvec::SmallVec::new();
        let mut evicted: Option<(Arc<VolumeFile>, Option<Arc<std::fs::File>>)> = None;
        let file = {
            // Opened and kept under the path lock, so a move, which holds
            // it, never meets a descriptor kept after it gave them up
            let path = self.path.read();
            #[cfg(feature = "test-failpoints")]
            crate::storage::failpoints::volume::volume_file_opened();
            let file = Arc::new(std::fs::File::open(&*path)?);
            let mut open = OPEN_READERS.lock();
            let mut slot = self.reader.lock();
            if let Some(kept) = &*slot {
                return Ok(Arc::clone(kept));
            }
            *slot = Some(Arc::clone(&file));
            drop(slot);
            open.retain(|weak| weak.strong_count() > 0);
            open.push(Arc::downgrade(self));
            // Past the limit, the file read longest ago gives its descriptor up
            if open.len() > KEPT_READERS {
                upgraded.extend(open.iter().filter_map(std::sync::Weak::upgrade));
                let oldest = upgraded
                    .iter()
                    .filter(|f| !Arc::ptr_eq(f, self))
                    .min_by_key(|f| f.last_read.load(Ordering::Relaxed))
                    .map(Arc::clone);
                if let Some(old) = oldest {
                    open.retain(|weak| !std::ptr::eq(weak.as_ptr(), Arc::as_ptr(&old)));
                    let descriptor = old.reader.lock().take();
                    evicted = Some((old, descriptor));
                }
            }
            file
        };
        drop(evicted);
        drop(upgraded);
        Ok(file)
    }

    /// Gives up the kept descriptor and the file's place among the kept,
    /// under the lock a descriptor is kept under
    pub(in crate::storage::volume) fn drop_reader(self: &Arc<Self>) {
        let mut open = OPEN_READERS.lock();
        if self.reader.lock().take().is_some() {
            open.retain(|weak| !std::ptr::eq(weak.as_ptr(), Arc::as_ptr(self)));
        }
    }

    /// Moves every file under `old_dir` to `new_dir` through `move_dir`:
    /// a holder's read meanwhile waits for the move and opens the new
    /// path after it; a failed move leaves every path as it was
    pub fn relocate(
        old_dir: &std::path::Path,
        new_dir: &std::path::Path,
        move_dir: impl FnOnce() -> std::io::Result<()>,
    ) -> std::io::Result<()> {
        let mut registry = VOLUME_FILES.lock();
        let (result, held) = Self::relocate_in(&mut registry, old_dir, new_dir, move_dir);
        // Strong holders outlive the registry lock: the last one's drop takes it
        drop(registry);
        drop(held);
        result
    }

    /// The move under the registry lock; a file whose last holder is
    /// letting go, its drop waiting on the lock, moves too, its place
    /// kept by id so that drop removes it where it is
    pub(super) fn relocate_in(
        registry: &mut VolumeFiles,
        old_dir: &std::path::Path,
        new_dir: &std::path::Path,
        move_dir: impl FnOnce() -> std::io::Result<()>,
    ) -> (std::io::Result<()>, Vec<Arc<VolumeFile>>) {
        let mut moved: Vec<(std::path::PathBuf, Arc<VolumeFile>)> = Vec::new();
        let mut letting_go: Vec<(std::path::PathBuf, u64)> = Vec::new();
        for (path, (id, file)) in registry.files.iter() {
            if !path.starts_with(old_dir) {
                continue;
            }
            match file.upgrade() {
                Some(file) => moved.push((path.clone(), file)),
                None => letting_go.push((path.clone(), *id)),
            }
        }
        let mut paths: Vec<_> = moved.iter().map(|(_, file)| file.path.write()).collect();
        // With the paths locked no block read opens; a kept descriptor
        // would stop a directory move on Windows
        for (_, file) in &moved {
            file.drop_reader();
        }
        let result = move_dir();
        if result.is_ok() {
            for ((old_path, file), path) in moved.iter().zip(paths.iter_mut()) {
                let Ok(rest) = old_path.strip_prefix(old_dir) else {
                    continue;
                };
                let new_path = new_dir.join(rest);
                registry.files.remove(old_path);
                registry
                    .files
                    .insert(new_path.clone(), (file.id, Arc::downgrade(file)));
                **path = new_path;
            }
            for (old_path, id) in letting_go {
                let Ok(rest) = old_path.strip_prefix(old_dir) else {
                    continue;
                };
                let new_path = new_dir.join(rest);
                if let Some(entry) = registry.files.remove(&old_path) {
                    registry.files.insert(new_path.clone(), entry);
                }
                registry.letting_go.insert(id, new_path);
            }
        }
        drop(paths);
        (result, moved.into_iter().map(|(_, file)| file).collect())
    }
}

impl Drop for VolumeFile {
    fn drop(&mut self) {
        #[cfg(any(test, feature = "test-failpoints"))]
        crate::storage::failpoints::volume::volume_file_dropped();
        // The kept descriptor closes before the wait on the registry: a
        // move holding it would otherwise meet an open file on Windows
        if self.reader.get_mut().take().is_some() {
            #[cfg(any(test, feature = "test-failpoints"))]
            crate::storage::failpoints::volume::volume_file_descriptor_closed(self.id);
        }
        // The file goes under the registry lock, which a move holds too
        let mut registry = VOLUME_FILES.lock();
        let path = registry
            .letting_go
            .remove(&self.id)
            .unwrap_or_else(|| self.path.get_mut().clone());
        if registry
            .files
            .get(&path)
            .is_some_and(|(_, file)| file.strong_count() == 0)
        {
            registry.files.remove(&path);
        }
        if self.retired.load(std::sync::atomic::Ordering::Acquire) {
            let _ = std::fs::remove_file(&path);
        }
        FILE_CLEANED.notify_all();
        drop(registry);
    }
}

/// Reads `buf.len()` bytes at `offset` without moving a shared cursor
pub(crate) fn read_exact_at(
    file: &std::fs::File,
    buf: &mut [u8],
    offset: u64,
) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        file.read_exact_at(buf, offset)
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        let mut done = 0;
        while done < buf.len() {
            let n = file.seek_read(&mut buf[done..], offset + done as u64)?;
            if n == 0 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "volume file ends inside a block",
                ));
            }
            done += n;
        }
        Ok(())
    }
    #[cfg(not(any(unix, windows)))]
    {
        // WASI has no stable positional read; every caller reads through a
        // handle it opened itself, so moving its cursor moves no one else's
        use std::io::{Read, Seek, SeekFrom};
        let mut file = file;
        file.seek(SeekFrom::Start(offset))?;
        file.read_exact(buf)
    }
}
