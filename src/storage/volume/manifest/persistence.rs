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

use std::io::{self, Write};
use std::path::Path;

use super::*;
use crate::storage::mvcc::PersistenceManager;

// Manifest file magic: "STMF" (SToolap ManiFest)
const MANIFEST_MAGIC: [u8; 4] = *b"STMF";
pub(super) const MANIFEST_VERSION: u32 = 9;
/// The last version without the table's id, still read
pub(super) const MANIFEST_VERSION_V8: u32 = 8;
/// The last version without file identities and with a CRC-32 IEEE, still read
const MANIFEST_VERSION_V7: u32 = 7;
/// The last version without dead copies, still read
const MANIFEST_VERSION_V6: u32 = 6;
/// A segment entry's fixed fields before V8
const SEGMENT_FIELDS_V7: usize = 56;
/// A V8 segment entry: the V7 fields, then the file identity (whether it
/// is known, the section table CRC, the length and the nonce)
pub(super) const SEGMENT_ENTRY_V8: usize = SEGMENT_FIELDS_V7 + 24;

/// The manifest's checksum: CRC-32C from V8, CRC-32 IEEE before
fn manifest_crc(version: u32, payload: &[u8]) -> u32 {
    if version >= MANIFEST_VERSION_V8 {
        crc32c::crc32c(payload)
    } else {
        crc32fast::hash(payload)
    }
}

/// A manifest as read from disk, with the tombstones stored beside it as
/// (row_id, commit_seq). The list is for building the tombstone map at open.
#[derive(Debug)]
pub struct StoredManifest {
    pub manifest: TableManifest,
    pub tombstones: Vec<(i64, u64)>,
}

/// Makes the entries of directory `path` durable; Windows flushes them
/// with the files and opens no directory for a sync
fn sync_dir(path: &Path) -> std::io::Result<()> {
    #[cfg(not(windows))]
    std::fs::File::open(path)?.sync_all()?;
    #[cfg(windows)]
    let _ = path;
    Ok(())
}

/// Makes durable, in this order, the entries of each of `table_dirs` (a
/// manifest renamed into one), their own entries in `volume_dir`, and the
/// entry of `volume_dir` in the database directory
pub fn sync_table_directories(volume_dir: &Path, table_dirs: &[PathBuf]) -> Result<()> {
    let above = [Some(volume_dir), volume_dir.parent()];
    for dir in table_dirs
        .iter()
        .map(|dir| Some(dir.as_path()))
        .chain(above)
    {
        let Some(dir) = dir else { continue };
        sync_dir(dir).map_err(|e| {
            crate::core::Error::internal(format!("failed to sync {}: {e}", dir.display()))
        })?;
    }
    Ok(())
}

/// The directory under `volume_dir` whose manifest is of table
/// `table_name`, as the manifest was last written: a table created with an
/// id keeps its files under the id, not its name
pub fn table_dir_named(volume_dir: &Path, table_name: &str) -> Option<PathBuf> {
    let entries = std::fs::read_dir(volume_dir).ok()?;
    entries.flatten().map(|entry| entry.path()).find(|dir| {
        TableManifest::read_from_disk(&dir.join("manifest.bin"))
            .is_ok_and(|stored| stored.manifest.table_name.eq_ignore_ascii_case(table_name))
    })
}

impl TableManifest {
    /// Serialize the manifest with the table's committed tombstones, as
    /// (row_id, commit_seq), to bytes (V6 format).
    pub fn serialize(&self, tombstones: &TombstoneSet) -> io::Result<Vec<u8>> {
        let mut buf = Vec::with_capacity(256);

        // Header
        buf.write_all(&MANIFEST_MAGIC)?;
        buf.write_all(&MANIFEST_VERSION.to_le_bytes())?;
        buf.write_all(&self.next_segment_id.to_le_bytes())?;
        buf.write_all(&self.checkpoint_lsn.to_le_bytes())?;

        // Table name
        let name_bytes = self.table_name.as_bytes();
        buf.write_all(&(name_bytes.len() as u32).to_le_bytes())?;
        buf.write_all(name_bytes)?;
        buf.write_all(&self.table_id.map_or(0, TableId::to_bits).to_le_bytes())?;

        // Segments
        buf.write_all(&(self.segments.len() as u32).to_le_bytes())?;
        for seg in &self.segments {
            buf.write_all(&(SEGMENT_ENTRY_V8 as u32).to_le_bytes())?;
            buf.write_all(&seg.segment_id.to_le_bytes())?;
            buf.write_all(&(seg.row_count as u64).to_le_bytes())?;
            buf.write_all(&seg.min_row_id.to_le_bytes())?;
            buf.write_all(&seg.max_row_id.to_le_bytes())?;
            buf.write_all(&seg.creation_lsn.to_le_bytes())?;
            buf.write_all(&seg.seal_seq.to_le_bytes())?;
            buf.write_all(&seg.schema_version.to_le_bytes())?;
            let identity = self.identities.get(&seg.segment_id);
            buf.write_all(&[u8::from(identity.is_some()), 0, 0, 0])?;
            buf.write_all(&identity.map_or(0, |i| i.table_crc).to_le_bytes())?;
            buf.write_all(&identity.map_or(0, |i| i.len).to_le_bytes())?;
            buf.write_all(&identity.map_or(0, |i| i.nonce).to_le_bytes())?;

            // File path as UTF-8 string
            let path_str = seg.file_path.to_string_lossy();
            let path_bytes = path_str.as_bytes();
            buf.write_all(&(path_bytes.len() as u32).to_le_bytes())?;
            buf.write_all(path_bytes)?;
        }

        // The rest in one reservation: tombstones, renames, drops and the CRC
        let renames: usize = self
            .column_renames
            .iter()
            .map(|(o, n)| 4 + o.len() + n.len())
            .sum();
        let drops: usize = self.dropped_columns.iter().map(|(n, _)| 10 + n.len()).sum();
        let dead: usize = self.dead_copies.values().map(|p| 12 + p.len() * 4).sum();
        buf.reserve(8 + tombstones.len() * 16 + 4 + renames + 4 + drops + 4 + dead + 4);

        // Tombstones: (row_id, commit_seq) pairs, in no set order
        buf.write_all(&(tombstones.len() as u64).to_le_bytes())?;
        for (row_id, commit_seq) in tombstones.iter() {
            buf.write_all(&row_id.to_le_bytes())?;
            buf.write_all(&commit_seq.to_le_bytes())?;
        }

        // Column renames: (old_name, new_name) pairs
        buf.write_all(&(self.column_renames.len() as u32).to_le_bytes())?;
        for (old_name, new_name) in &self.column_renames {
            let ob = old_name.as_bytes();
            buf.write_all(&(ob.len() as u16).to_le_bytes())?;
            buf.write_all(ob)?;
            let nb = new_name.as_bytes();
            buf.write_all(&(nb.len() as u16).to_le_bytes())?;
            buf.write_all(nb)?;
        }

        // Dropped columns: (name, schema_version) pairs
        buf.write_all(&(self.dropped_columns.len() as u32).to_le_bytes())?;
        for (name, version) in &self.dropped_columns {
            let nb = name.as_bytes();
            buf.write_all(&(nb.len() as u16).to_le_bytes())?;
            buf.write_all(nb)?;
            buf.write_all(&version.to_le_bytes())?;
        }

        // Dead copies (V7): per segment, the positions that never got authority
        buf.write_all(&(self.dead_copies.len() as u32).to_le_bytes())?;
        for (seg_id, positions) in &self.dead_copies {
            buf.write_all(&seg_id.to_le_bytes())?;
            buf.write_all(&(positions.len() as u32).to_le_bytes())?;
            for pos in positions.iter() {
                buf.write_all(&pos.to_le_bytes())?;
            }
        }

        // Trailing CRC-32C over the entire payload
        let crc = manifest_crc(MANIFEST_VERSION, &buf);
        buf.write_all(&crc.to_le_bytes())?;

        Ok(buf)
    }

    /// Deserialize a manifest and its tombstones from bytes. Only V6 format
    /// is supported.
    pub fn deserialize(data: &[u8]) -> io::Result<StoredManifest> {
        if data.len() < 28 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "manifest too small",
            ));
        }
        if data[0..4] != MANIFEST_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid manifest magic",
            ));
        }
        let mut pos = 4;

        let version = read_u32(data, &mut pos)?;
        if !(MANIFEST_VERSION_V6..=MANIFEST_VERSION).contains(&version) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "unsupported manifest version {} (expected {} to {})",
                    version, MANIFEST_VERSION_V6, MANIFEST_VERSION
                ),
            ));
        }

        // Verify trailing CRC32 before parsing the rest.
        let payload = &data[..data.len() - 4];
        let stored_crc = u32::from_le_bytes(
            data[data.len() - 4..]
                .try_into()
                .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "bad CRC bytes"))?,
        );
        let computed_crc = manifest_crc(version, payload);
        if stored_crc != computed_crc {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "manifest CRC mismatch: stored={:#010x}, computed={:#010x}",
                    stored_crc, computed_crc
                ),
            ));
        }

        let next_segment_id = read_u64(data, &mut pos)?;
        let checkpoint_lsn = read_u64(data, &mut pos)?;

        // Table name
        let name_len = read_u32(data, &mut pos)? as usize;
        if pos + name_len > data.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "manifest truncated at table name",
            ));
        }
        let table_name = std::str::from_utf8(&data[pos..pos + name_len])
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        pos += name_len;
        let table_id = if version >= MANIFEST_VERSION {
            let bytes = data.get(pos..pos + 16).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "manifest truncated at table id")
            })?;
            pos += 16;
            bytes
                .try_into()
                .ok()
                .and_then(|bytes| TableId::from_bits(u128::from_le_bytes(bytes)))
        } else {
            None
        };

        // Segments: fixed fields, from V8 behind their own length, then the
        // variable-length path
        let seg_count = read_u32(data, &mut pos)? as usize;
        let mut segments = Vec::with_capacity(seg_count);
        let mut identities = KeyMap::default();
        for _ in 0..seg_count {
            let entry = if version >= MANIFEST_VERSION_V8 {
                read_u32(data, &mut pos)? as usize
            } else {
                SEGMENT_FIELDS_V7
            };
            if entry < SEGMENT_FIELDS_V7 || entry > data.len() - pos {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "manifest truncated at segment",
                ));
            }
            let entry_end = pos + entry;
            let segment_id = read_u64(data, &mut pos)?;
            let row_count = read_u64(data, &mut pos)? as usize;
            let min_row_id = read_i64(data, &mut pos)?;
            let max_row_id = read_i64(data, &mut pos)?;
            let creation_lsn = read_u64(data, &mut pos)?;
            let seal_seq = read_u64(data, &mut pos)?;
            let schema_version = read_u64(data, &mut pos)?;
            if entry >= SEGMENT_ENTRY_V8 && data[pos] != 0 {
                let mut at = pos + 4;
                let table_crc = read_u32(data, &mut at)?;
                let len = read_u64(data, &mut at)?;
                let nonce = read_u64(data, &mut at)?;
                let identity = super::writer::FileIdentity {
                    len,
                    nonce,
                    table_crc,
                };
                identities.insert(segment_id, identity);
            }
            // Fields a later writer appended are skipped
            pos = entry_end;

            let path_len = read_u32(data, &mut pos)? as usize;
            if pos + path_len > data.len() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "manifest truncated at path",
                ));
            }
            let path_str = std::str::from_utf8(&data[pos..pos + path_len])
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            pos += path_len;

            segments.push(SegmentMeta {
                segment_id,
                file_path: PathBuf::from(path_str),
                row_count,
                min_row_id,
                max_row_id,
                creation_lsn,
                seal_seq,
                schema_version,
            });
        }

        // Last 4 bytes are CRC, so stop before them.
        let data_end = data.len() - 4;

        // Tombstones: (row_id: i64, commit_seq: u64) pairs
        let mut tombstones = Vec::new();
        if pos + 8 <= data_end {
            let tombstone_count = read_u64(data, &mut pos)? as usize;
            tombstones.reserve(tombstone_count);
            for _ in 0..tombstone_count {
                if pos + 16 > data_end {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "manifest truncated at tombstone entry",
                    ));
                }
                let row_id = read_i64(data, &mut pos)?;
                let commit_seq = read_u64(data, &mut pos)?;
                tombstones.push((row_id, commit_seq));
            }
        }

        // Column renames: (old_name, new_name) pairs
        let mut column_renames = Vec::new();
        if pos + 4 <= data_end {
            let rename_count = read_u32(data, &mut pos)? as usize;
            column_renames.reserve(rename_count);
            for _ in 0..rename_count {
                if pos + 2 > data_end {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "manifest truncated at column rename entry",
                    ));
                }
                let old_len = u16::from_le_bytes(data[pos..pos + 2].try_into().map_err(|_| {
                    io::Error::new(io::ErrorKind::InvalidData, "truncated rename old_name len")
                })?) as usize;
                pos += 2;
                if pos + old_len > data_end {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "manifest truncated at column rename old_name",
                    ));
                }
                let old_name = std::str::from_utf8(&data[pos..pos + old_len])
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
                pos += old_len;
                if pos + 2 > data_end {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "manifest truncated at column rename new_name len",
                    ));
                }
                let new_len = u16::from_le_bytes(data[pos..pos + 2].try_into().map_err(|_| {
                    io::Error::new(io::ErrorKind::InvalidData, "truncated rename new_name len")
                })?) as usize;
                pos += 2;
                if pos + new_len > data_end {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "manifest truncated at column rename new_name",
                    ));
                }
                let new_name = std::str::from_utf8(&data[pos..pos + new_len])
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
                pos += new_len;
                column_renames.push((SmartString::from(old_name), SmartString::from(new_name)));
            }
        }

        // Dropped columns: (name, schema_version) pairs
        let mut dropped_columns = Vec::new();
        if pos + 4 <= data_end {
            let count = read_u32(data, &mut pos)? as usize;
            for _ in 0..count {
                if pos + 2 > data_end {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "manifest truncated at dropped column entry",
                    ));
                }
                let nlen = u16::from_le_bytes(data[pos..pos + 2].try_into().map_err(|_| {
                    io::Error::new(io::ErrorKind::InvalidData, "truncated dropped col name")
                })?) as usize;
                pos += 2;
                if pos + nlen > data_end {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "manifest truncated at dropped column name",
                    ));
                }
                let name = std::str::from_utf8(&data[pos..pos + nlen])
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
                pos += nlen;
                let drop_version = read_u64(data, &mut pos)?;
                dropped_columns.push((SmartString::from(name), drop_version));
            }
        }

        // Dead copies: from V7; a V6 manifest's segments are fully authoritative
        let mut dead_copies: KeyMap<u64, Arc<[u32]>> = KeyMap::default();
        if version >= MANIFEST_VERSION_V7 {
            let count = read_u32(data, &mut pos)? as usize;
            for _ in 0..count {
                let seg_id = read_u64(data, &mut pos)?;
                let n = read_u32(data, &mut pos)? as usize;
                if pos + n * 4 > data_end {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "manifest truncated at dead copies",
                    ));
                }
                let positions: Arc<[u32]> = (0..n)
                    .map(|i| {
                        let at = pos + i * 4;
                        u32::from_le_bytes([data[at], data[at + 1], data[at + 2], data[at + 3]])
                    })
                    .collect();
                pos += n * 4;
                dead_copies.insert(seg_id, positions);
            }
        }

        Ok(StoredManifest {
            manifest: Self {
                table_name: SmartString::from(table_name),
                table_id,
                segments,
                next_segment_id,
                checkpoint_lsn,
                column_renames,
                dropped_columns,
                dead_copies,
                identities,
            },
            tombstones,
        })
    }

    /// Write the manifest with the table's committed tombstones to disk
    /// atomically.
    pub fn write_to_disk(&self, path: &Path, tombstones: &TombstoneSet) -> Result<()> {
        let data = self.serialize(tombstones).map_err(|e| {
            crate::core::Error::internal(format!("failed to serialize manifest: {}", e))
        })?;

        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| {
                crate::core::Error::internal(format!("failed to create manifest dir: {}", e))
            })?;
        }

        // Write to tmp file and fsync BEFORE rename for crash safety.
        let tmp_path = path.with_extension("manifest.tmp");
        {
            use std::io::Write;
            let mut f = std::fs::File::create(&tmp_path).map_err(|e| {
                crate::core::Error::internal(format!("failed to create manifest tmp file: {}", e))
            })?;
            f.write_all(&data).map_err(|e| {
                crate::core::Error::internal(format!("failed to write manifest: {}", e))
            })?;
            super::super::io::sync_ordered(&f).map_err(|e| {
                crate::core::Error::internal(format!("failed to fsync manifest: {}", e))
            })?;
        }
        std::fs::rename(&tmp_path, path).map_err(|e| {
            crate::core::Error::internal(format!("failed to rename manifest: {}", e))
        })?;
        // The full sync of the directory makes the rename durable, and
        // with it everything the publication ordered before this point.
        // Windows does not support opening directories for fsync;
        // NTFS metadata is flushed with the file's sync_all().
        #[cfg(not(windows))]
        if let Some(parent) = path.parent() {
            let d = std::fs::File::open(parent).map_err(|e| {
                crate::core::Error::internal(format!("failed to open dir for fsync: {}", e))
            })?;
            d.sync_all().map_err(|e| {
                crate::core::Error::internal(format!("failed to fsync manifest dir: {}", e))
            })?;
        }
        Ok(())
    }

    /// Read a manifest and its tombstones from disk.
    pub fn read_from_disk(path: &Path) -> Result<StoredManifest> {
        let data = std::fs::read(path)
            .map_err(|e| crate::core::Error::internal(format!("failed to read manifest: {}", e)))?;
        Self::deserialize(&data).map_err(|e| {
            crate::core::Error::internal(format!("failed to deserialize manifest: {}", e))
        })
    }
}

impl SegmentManager {
    /// The directory of the table's files, None for a memory-only database
    pub fn table_dir(&self) -> Option<PathBuf> {
        let dir = self.volume_dir.as_ref()?;
        Some(self.dir_in(dir, self.table_name.read().as_str()))
    }

    /// The table's directory under `volume_dir`: its id's, or `table_name`'s
    /// for a table created before ids and for one that awaits its move
    fn dir_in(&self, volume_dir: &Path, table_name: &str) -> PathBuf {
        match self.table_id().filter(|_| !self.awaits_move()) {
            Some(id) => volume_dir.join(id.to_string()),
            None => volume_dir.join(table_name),
        }
    }

    /// Makes the directory of a table created now, which no other table
    /// had, and its empty manifest durable, with the directory's entry and
    /// the entry of `volumes/`, which an earlier attempt may have made
    /// without syncing: from then on a table whose record carries the id
    /// has a manifest
    pub fn create_files(&self) -> Result<()> {
        let (Some(volume_dir), Some(table_dir)) = (self.volume_dir.as_ref(), self.table_dir())
        else {
            return Ok(());
        };
        let fail = |what: &str, path: &Path, e: std::io::Error| {
            crate::core::Error::internal(format!("failed to {what} {}: {e}", path.display()))
        };
        std::fs::create_dir_all(volume_dir).map_err(|e| fail("create", volume_dir, e))?;
        std::fs::create_dir(&table_dir).map_err(|e| fail("create", &table_dir, e))?;
        // A table made now has nothing a commit could have changed
        self.persist_manifest_only(None)?;
        sync_dir(volume_dir).map_err(|e| fail("sync", volume_dir, e))?;
        if let Some(root) = volume_dir.parent() {
            sync_dir(root).map_err(|e| fail("sync", root, e))?;
        }
        Ok(())
    }

    /// Resolve a file owner while table renames are excluded.
    pub(crate) fn file_of(&self, seg_id: u64) -> Option<Arc<super::writer::VolumeFile>> {
        let _reload = self.reloading.lock();
        let path = self.table_dir()?.join(format!("vol_{:016x}.vol", seg_id));
        #[cfg(any(test, feature = "test-failpoints"))]
        crate::storage::failpoints::volume::volume_file_path_resolved();
        Some(super::writer::VolumeFile::shared(&path))
    }

    /// Each listed segment backed by a file: its id, the file's handle and
    /// the identity the manifest records for it, for PRAGMA VERIFY to read
    /// once the locks are let go; the handle keeps the file in place. A
    /// segment that did not load at open is named by its file's path
    #[allow(clippy::type_complexity)]
    pub fn verify_targets(
        &self,
    ) -> Vec<(
        u64,
        Arc<super::writer::VolumeFile>,
        Option<super::writer::FileIdentity>,
    )> {
        // Taken under the locks; a path is resolved after them, since
        // `file_of` takes the reload lock, which is taken before them
        let room = MapRoom::make();
        let manifest = self.manifest.read();
        let listed: Vec<_> = self.with_map(room, |segments| {
            manifest
                .segments
                .iter()
                .filter_map(|meta| {
                    let file = match segments.get(&meta.segment_id) {
                        Some(segment) => Some(Arc::clone(segment.file.as_ref()?)),
                        None => None,
                    };
                    let recorded = manifest.identities.get(&meta.segment_id).copied();
                    Some((meta.segment_id, file, recorded))
                })
                .collect()
        });
        drop(manifest);
        listed
            .into_iter()
            .filter_map(|(segment_id, file, recorded)| {
                let file = match file {
                    Some(file) => file,
                    None => self.file_of(segment_id)?,
                };
                Some((segment_id, file, recorded))
            })
            .collect()
    }

    /// Rename this segment manager's table (for ALTER TABLE RENAME).
    pub fn rename(&self, new_name: &str) {
        *self.table_name.write() = SmartString::from(new_name);
        self.manifest.write().table_name = SmartString::from(new_name);
    }

    /// Renames the table and moves its files as one step under the
    /// reload lock: `move_dir` moves the directory and moves every
    /// holder's path with it, and the name changes only once the move
    /// succeeded, so a reload meanwhile waits and then looks in the
    /// right place. A failed move leaves the name and the files as they
    /// were
    pub fn rename_with(
        &self,
        new_name: &str,
        move_dir: impl FnOnce() -> std::io::Result<()>,
    ) -> std::io::Result<()> {
        let _reload = self.reloading.lock();
        move_dir()?;
        #[cfg(any(test, feature = "test-failpoints"))]
        crate::storage::failpoints::volume::rename_directory_moved();
        self.rename(new_name);
        Ok(())
    }

    /// Whether the table has its id while its files lie under its name
    pub fn awaits_move(&self) -> bool {
        self.awaits_move.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Notes that this manager was loaded from the directory named after
    /// its table though its manifest carries an id: `take_id` stopped there
    pub fn loaded_under_name(&self) {
        self.awaits_move
            .store(true, std::sync::atomic::Ordering::Release);
    }

    /// Gives a table created before ids the id `id`, written into its
    /// manifest where it lies. The directory moves by `move_to_id_directory`,
    /// once the log restates the table with the id
    pub fn take_id(&self, id: TableId, log: &PersistenceManager) -> Result<()> {
        self.loaded_under_name();
        self.manifest.write().table_id = Some(id);
        let _ = self.table_id.set(id);
        self.persist_manifest_only(Some(log))?;
        #[cfg(any(test, feature = "test-failpoints"))]
        crate::storage::failpoints::volume::adoption_manifest_written();
        Ok(())
    }

    /// Moves the directory named after the table to its id's, under the
    /// reload lock, every holder of a file with it
    pub fn move_to_id_directory(&self) -> Result<()> {
        let (Some(volume_dir), Some(old_dir), Some(id)) =
            (self.volume_dir.as_ref(), self.table_dir(), self.table_id())
        else {
            return Ok(());
        };
        let new_dir = volume_dir.join(id.to_string());
        let _reload = self.reloading.lock();
        super::writer::VolumeFile::relocate(&old_dir, &new_dir, || {
            std::fs::rename(&old_dir, &new_dir)
        })
        .and_then(|()| sync_dir(volume_dir))
        .map_err(|e| {
            crate::core::Error::internal(format!(
                "failed to move {} to {}: {}",
                old_dir.display(),
                new_dir.display(),
                e
            ))
        })?;
        self.awaits_move
            .store(false, std::sync::atomic::Ordering::Release);
        #[cfg(any(test, feature = "test-failpoints"))]
        crate::storage::failpoints::volume::adoption_directory_moved();
        Ok(())
    }

    /// Persist the manifest to disk (includes tombstones). `log` as in
    /// `persist_manifest_only`
    pub fn persist(&self, log: Option<&PersistenceManager>) -> Result<()> {
        self.persist_manifest_only(log)
    }

    /// Persist only the manifest. `log` is synced between the capture and the
    /// write: a manifest that hides or drops a row by a commit the log then
    /// lost would leave neither the row's old value nor its new one. `None` is
    /// only for a manager with no log, or a new table no commit has touched
    pub fn persist_manifest_only(&self, log: Option<&PersistenceManager>) -> Result<()> {
        let Some(ref vol_dir) = self.volume_dir else {
            return Ok(());
        };

        // The manifest and the tombstones are taken together, manifest first;
        // the list is built and written outside both locks
        let _persisting = self.persisting.lock();
        if self.retired.load(std::sync::atomic::Ordering::Acquire) {
            return Ok(());
        }
        let loaded = self.map(MapRoom::make());
        let (manifest, tombstones) = {
            let mut manifest = self.manifest.write();
            // A segment's identity is recorded once, from the volume first
            // seen with it; a volume reloaded later never replaces it
            let TableManifest {
                segments,
                identities,
                ..
            } = &mut *manifest;
            let mut recorded = KeyMap::default();
            recorded.reserve(segments.len());
            for seg in segments.iter() {
                let identity = identities.get(&seg.segment_id).copied().or_else(|| {
                    loaded
                        .get(&seg.segment_id)
                        .and_then(|s| s.volume.meta.file_identity.get().copied())
                });
                if let Some(identity) = identity {
                    recorded.insert(seg.segment_id, identity);
                }
            }
            *identities = recorded;
            let tombstones = self.tombstones.read().snapshot();
            (manifest.clone(), tombstones)
        };
        drop(loaded);
        #[cfg(any(test, feature = "test-failpoints"))]
        crate::storage::failpoints::volume::manifest_captured();
        if let Some(log) = log {
            log.sync_seen_commits()?;
        }
        #[cfg(feature = "test-failpoints")]
        if crate::storage::failpoints::volume::manifest_write_fails() {
            return Err(crate::core::Error::internal(
                "failpoint: manifest write failed",
            ));
        }
        let table_dir = self.dir_in(vol_dir, manifest.table_name.as_str());
        std::fs::create_dir_all(&table_dir).map_err(|e| {
            crate::core::Error::internal(format!("failed to create table dir: {}", e))
        })?;

        let manifest_path = table_dir.join("manifest.bin");
        manifest.write_to_disk(&manifest_path, &tombstones)?;

        Ok(())
    }

    /// Removes the manifest of a dropped table, after its volumes: from then
    /// on no persist of this manager writes one again
    pub fn retire(&self) -> Result<()> {
        let _persisting = self.persisting.lock();
        self.retired
            .store(true, std::sync::atomic::Ordering::Release);
        let Some(table_dir) = self.table_dir() else {
            return Ok(());
        };
        let path = table_dir.join("manifest.bin");
        match std::fs::remove_file(&path) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(
                crate::core::Error::internal(format!("failed to remove {:?}: {}", path, e)),
            ),
            _ => Ok(()),
        }
    }

    /// Load manifest from disk.
    pub fn load_from_disk(table_name: &str, volume_dir: &Path) -> Result<Option<Self>> {
        let table_dir = volume_dir.join(table_name);
        let manifest_path = table_dir.join("manifest.bin");

        if !manifest_path.try_exists()? {
            return Ok(None);
        }

        let stored = TableManifest::read_from_disk(&manifest_path)?;
        let manager = Self::from_manifest(stored, Some(volume_dir.to_path_buf()));

        Ok(Some(manager))
    }
}

// Helper functions for binary deserialization — return errors on truncation
#[inline]
fn read_u32(data: &[u8], pos: &mut usize) -> std::io::Result<u32> {
    let end = *pos + 4;
    if end > data.len() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "truncated manifest: expected u32",
        ));
    }
    let v = u32::from_le_bytes([data[*pos], data[*pos + 1], data[*pos + 2], data[*pos + 3]]);
    *pos = end;
    Ok(v)
}

#[inline]
fn read_u64(data: &[u8], pos: &mut usize) -> std::io::Result<u64> {
    let end = *pos + 8;
    if end > data.len() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "truncated manifest: expected u64",
        ));
    }
    let v = u64::from_le_bytes([
        data[*pos],
        data[*pos + 1],
        data[*pos + 2],
        data[*pos + 3],
        data[*pos + 4],
        data[*pos + 5],
        data[*pos + 6],
        data[*pos + 7],
    ]);
    *pos = end;
    Ok(v)
}

#[inline]
fn read_i64(data: &[u8], pos: &mut usize) -> std::io::Result<i64> {
    let end = *pos + 8;
    if end > data.len() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "truncated manifest: expected i64",
        ));
    }
    let v = i64::from_le_bytes([
        data[*pos],
        data[*pos + 1],
        data[*pos + 2],
        data[*pos + 3],
        data[*pos + 4],
        data[*pos + 5],
        data[*pos + 6],
        data[*pos + 7],
    ]);
    *pos = end;
    Ok(v)
}
