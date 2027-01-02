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

use super::record::{WAL_ENTRY_MAGIC, WAL_FORMAT_VERSION, WAL_HEADER_SIZE};
use super::scan::{PassedOver, WalRecords, WAL_INDEX_BYTES, WAL_READ_CHUNK};
use super::*;
use tempfile::tempdir;

#[test]
fn test_wal_operation_type() {
    assert_eq!(WALOperationType::from_u8(1), Some(WALOperationType::Insert));
    assert_eq!(WALOperationType::from_u8(4), Some(WALOperationType::Commit));
    assert_eq!(WALOperationType::from_u8(0), None);
    assert_eq!(
        WALOperationType::from_u8(11),
        Some(WALOperationType::CreateView)
    );
    assert_eq!(
        WALOperationType::from_u8(12),
        Some(WALOperationType::DropView)
    );
    assert_eq!(
        WALOperationType::from_u8(13),
        Some(WALOperationType::TruncateTable)
    );
    assert_eq!(WALOperationType::from_u8(14), None); // ColdDelete removed

    assert!(WALOperationType::CreateTable.is_ddl());
    assert!(WALOperationType::CreateView.is_ddl());
    assert!(WALOperationType::DropView.is_ddl());
    assert!(WALOperationType::TruncateTable.is_ddl());
    assert!(!WALOperationType::Insert.is_ddl());
    assert!(WALOperationType::Commit.is_transaction_end());
    assert!(!WALOperationType::Insert.is_transaction_end());
}

#[test]
fn a_record_is_compressed_and_reads_back_whatever_came_before() {
    let periodic = |len: usize| (0..len).map(|i| (i % 7) as u8).collect::<Vec<u8>>();
    // Matches that a 4-byte hash finds and a 5-byte hash does not
    let mut short_matches = b"zABCDxABCDy".to_vec();
    short_matches.resize(64, 0);
    // Small, either side of the 64 KiB LZ4 window, past it, then small
    // again, so the kept table holds entries of earlier records
    let payloads = [
        periodic(64),
        periodic(300),
        periodic(5_000),
        periodic(u16::MAX as usize - 1),
        periodic(u16::MAX as usize),
        periodic(70_000),
        short_matches,
        periodic(300),
    ];
    for data in payloads {
        let len = data.len();
        let entry = WALEntry::new(
            1,
            "t".to_string(),
            2,
            WALOperationType::Insert,
            data.clone(),
        );
        let encoded = entry.encode();
        let flags = WalFlags::from_byte(encoded[5]);
        assert!(
            flags.contains(WalFlags::COMPRESSED),
            "{len} bytes: the record is not compressed"
        );
        assert!(
            encoded.len() < entry.encode_payload(&data, false).len(),
            "{len} bytes: the compressed record is not shorter"
        );
        let decoded = WALEntry::decode(0, 0, flags, &encoded[32..]).unwrap();
        assert!(
            decoded.data == data,
            "{len} bytes: the data read back differs"
        );
    }
}

/// A transaction kept in a thread-local writes its marker while the thread
/// ends, after the thread's encoding buffers are gone
#[test]
fn a_record_is_encoded_while_its_thread_ends() {
    struct Last(std::sync::mpsc::Sender<Vec<u8>>);
    impl Drop for Last {
        fn drop(&mut self) {
            let _ = self.0.send(WALEntry::abort_marker(10).encode());
        }
    }
    thread_local! {
        static LAST: std::cell::RefCell<Option<Last>> = const { std::cell::RefCell::new(None) };
    }
    let (send, encoded) = std::sync::mpsc::channel();
    let thread = std::thread::spawn(move || {
        // Made before the buffers, so dropped after them
        LAST.with(|last| *last.borrow_mut() = Some(Last(send)));
        WALEntry::commit_marker(9).encode();
    });
    assert!(thread.join().is_ok());
    let encoded = encoded.recv().unwrap();
    let flags = WalFlags::from_byte(encoded[5]);
    let read = WALEntry::decode(0, 0, flags, &encoded[32..]).unwrap();
    assert!(read.is_abort_marker() && read.txn_id == 10);
}

/// Recorded from the encoder that made a buffer for each record. Encoded
/// one after another on one thread: the compressor's table carries over
#[test]
fn a_record_keeps_the_bytes_it_was_written_with() {
    let periodic = |len: usize| (0..len).map(|i| (i % 7) as u8).collect::<Vec<u8>>();
    let noise = |len: usize| {
        let mut x = 0x2545_f491_4f6c_dd1d_u64;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x as u8
        };
        (0..len).map(|_| next()).collect::<Vec<u8>>()
    };
    let row =
        |data: Vec<u8>| WALEntry::new(9, "orders".to_string(), -4, WALOperationType::Update, data);
    // The record, its flags, its length and the CRC of its data portion
    let records = [
        (row(Vec::new()), 16, 73, 0x48b9_a357),
        (row(periodic(10)), 16, 83, 0xecb8_ac13),
        (row(periodic(63)), 16, 136, 0x5c89_438d),
        (row(periodic(64)), 17, 95, 0xb280_20fe),
        (row(noise(64)), 16, 137, 0x3233_830e),
        (row(periodic(300)), 17, 96, 0xabcc_6863),
        (row(noise(300)), 16, 373, 0xc262_051c),
        (WALEntry::commit_marker(9), 18, 67, 0xe196_017d),
        (WALEntry::abort_marker(10), 20, 67, 0x2f28_e18b),
        (row(periodic(70_000)), 17, 369, 0xb05a_a1c3),
        (row(noise(70_000)), 16, 70_073, 0xf877_3ef5),
        (row(periodic(300)), 17, 96, 0xabcc_6863),
        (row(noise(10)), 16, 83, 0x1f8a_9cc4),
    ];
    for (n, (mut entry, flags, len, crc)) in records.into_iter().enumerate() {
        entry.timestamp = 1_700_000_000_123_456_789;
        let encoded = entry.encode();
        let mut header = [0; 32];
        header[..8].copy_from_slice(&[0x57, 0x41, 0x4C, 0x45, 2, flags, 32, 0]);
        header[24..28].copy_from_slice(&(len as u32 - 36).to_le_bytes());
        let (data, stored) = encoded[32..].split_at(encoded.len() - 36);
        assert_eq!(
            (encoded.len(), crc32fast::hash(data), &encoded[..32]),
            (len, crc, &header[..]),
            "record {n}"
        );
        assert_eq!(stored, u32::to_le_bytes(crc), "record {n}");
    }
}

#[test]
fn a_record_compressed_by_lz4_flex_reads_back() {
    // 300 bytes of `i % 7` as lz4_flex 0.13 `compress_prepend_size` wrote them
    let packed = [
        44, 1, 0, 0, 127, 0, 1, 2, 3, 4, 5, 6, 7, 0, 255, 13, 96, 0, 1, 2, 3, 4, 5,
    ];
    let data = (0..300).map(|i| (i % 7) as u8).collect::<Vec<u8>>();
    let entry = WALEntry::new(1, "t".to_string(), 2, WALOperationType::Insert, Vec::new());
    let encoded = entry.encode_payload(&packed, true);
    let flags = WalFlags::from_byte(encoded[5]);
    let decoded = WALEntry::decode(0, 0, flags, &encoded[32..]).unwrap();
    assert!(decoded.data == data, "the data read back differs");
}

#[test]
fn a_compressed_record_written_back_raw_clears_the_compressed_flag() {
    // Bytes LZ4 cannot shrink, stored compressed (as another encoder may
    // have stored them), so writing the decoded entry back takes the raw
    // fallback
    let mut x = 0x2545_f491_4f6c_dd1d_u64;
    let data: Vec<u8> = (0..300)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x as u8
        })
        .collect();
    let packed = crate::storage::lz4::compress_prepend_size(&data);
    let entry = WALEntry::new(1, "t".to_string(), 2, WALOperationType::Insert, Vec::new());
    let stored = entry.encode_payload(&packed, true);
    let read = WALEntry::decode(0, 0, WalFlags::from_byte(stored[5]), &stored[32..]).unwrap();
    assert!(read.flags.contains(WalFlags::COMPRESSED));
    assert!(read.data == data, "the stored data reads back differently");

    let rewritten = read.encode();
    let flags = WalFlags::from_byte(rewritten[5]);
    assert!(
        !flags.contains(WalFlags::COMPRESSED),
        "the raw record keeps the COMPRESSED flag"
    );
    let reread = WALEntry::decode(0, 0, flags, &rewritten[32..]).unwrap();
    assert!(
        reread.data == data,
        "the rewritten data reads back differently"
    );
}

#[test]
fn test_wal_entry_encode_decode() {
    let mut entry = WALEntry::new(
        123,
        "test_table".to_string(),
        456,
        WALOperationType::Insert,
        vec![1, 2, 3, 4],
    );
    entry.lsn = 42; // Set LSN for encoding
    entry.previous_lsn = 41; // Set previous LSN for chaining
    entry.flags = WalFlags::NONE;

    let encoded = entry.encode();
    assert!(!encoded.is_empty());

    // 32-byte header format: magic(4) + version(1) + flags(1) + header_size(2) +
    // LSN(8) + prev_lsn(8) + entry_size(4) + reserved(4) = 32 bytes
    // Verify header
    let magic = u32::from_le_bytes(encoded[0..4].try_into().unwrap());
    assert_eq!(magic, WAL_ENTRY_MAGIC);
    let version = encoded[4];
    assert_eq!(version, WAL_FORMAT_VERSION);
    let flags = WalFlags::from_byte(encoded[5]);
    assert_eq!(flags, WalFlags::NONE);
    let header_size = u16::from_le_bytes(encoded[6..8].try_into().unwrap());
    assert_eq!(header_size, WAL_HEADER_SIZE);
    let lsn = u64::from_le_bytes(encoded[8..16].try_into().unwrap());
    assert_eq!(lsn, 42);
    let previous_lsn = u64::from_le_bytes(encoded[16..24].try_into().unwrap());
    assert_eq!(previous_lsn, 41);

    // Data starts at offset 32, includes CRC at end
    let decoded = WALEntry::decode(entry.lsn, entry.previous_lsn, flags, &encoded[32..]).unwrap();

    assert_eq!(decoded.lsn, entry.lsn);
    assert_eq!(decoded.previous_lsn, entry.previous_lsn);
    assert_eq!(decoded.flags, entry.flags);
    assert_eq!(decoded.txn_id, 123);
    assert_eq!(decoded.table_name, "test_table");
    assert_eq!(decoded.row_id, 456);
    assert_eq!(decoded.operation, WALOperationType::Insert);
    assert_eq!(decoded.data, vec![1, 2, 3, 4]);
}

#[test]
fn test_wal_entry_crc_validation() {
    let mut entry = WALEntry::new(
        1,
        "test".to_string(),
        100,
        WALOperationType::Insert,
        vec![1, 2, 3],
    );
    entry.lsn = 1;
    entry.previous_lsn = 0;
    entry.flags = WalFlags::NONE;

    let mut encoded = entry.encode();

    // Corrupt the data portion (after 32-byte header)
    if encoded.len() > 40 {
        encoded[40] ^= 0xFF; // Flip some bits in data portion
    }

    // Decode should fail due to CRC mismatch
    let result = WALEntry::decode(entry.lsn, entry.previous_lsn, entry.flags, &encoded[32..]);
    assert!(result.is_err());
    assert!(result
        .unwrap_err()
        .to_string()
        .contains("checksum mismatch"));
}

#[test]
fn test_wal_entry_magic_marker() {
    let mut entry = WALEntry::new(1, "test".to_string(), 1, WALOperationType::Insert, vec![]);
    entry.lsn = 1;

    let encoded = entry.encode();

    // Check magic marker at the beginning
    let magic = u32::from_le_bytes(encoded[0..4].try_into().unwrap());
    assert_eq!(magic, WAL_ENTRY_MAGIC);
}

#[test]
fn test_marker_entry_detection() {
    let marker = WALEntry {
        lsn: 100,
        previous_lsn: 99,
        flags: WalFlags::NONE,
        txn_id: MARKER_TXN_ID,
        table_name: String::new(),
        row_id: 0,
        operation: WALOperationType::Commit,
        data: Vec::new(),
        timestamp: 0,
    };
    assert!(marker.is_marker_entry());

    let normal = WALEntry::new(1, "test".to_string(), 1, WALOperationType::Insert, vec![]);
    assert!(!normal.is_marker_entry());
}

#[test]
fn test_wal_entry_commit_rollback() {
    let commit = WALEntry::commit(100);
    assert_eq!(commit.txn_id, 100);
    assert_eq!(commit.operation, WALOperationType::Commit);
    assert!(commit.table_name.is_empty());

    let rollback = WALEntry::rollback(200);
    assert_eq!(rollback.txn_id, 200);
    assert_eq!(rollback.operation, WALOperationType::Rollback);
}

#[test]
fn a_record_keeps_the_leap_second_flag_it_was_made_or_read_with() {
    let made = WALEntry::new(1, "t".to_string(), 1, WALOperationType::Insert, vec![1]);
    assert!(made.flags.contains(WalFlags::NO_LEAP_SECOND));
    assert!(WALEntry::commit(1).flags.contains(WalFlags::NO_LEAP_SECOND));
    let written = WalFlags::from_byte(made.encode()[5]);
    assert!(written.contains(WalFlags::NO_LEAP_SECOND));

    // A record of an older build carries none, read or written again
    let mut older = WALEntry::new(1, "t".to_string(), 1, WALOperationType::Insert, vec![1]);
    older.flags = WalFlags::NONE;
    let encoded = older.encode();
    let flags = WalFlags::from_byte(encoded[5]);
    let read = WALEntry::decode(0, 0, flags, &encoded[32..]).unwrap();
    assert_eq!(read.flags, WalFlags::NONE);
    assert_eq!(WalFlags::from_byte(read.encode()[5]), WalFlags::NONE);
}

#[test]
fn test_wal_flags() {
    // Test flag operations
    let mut flags = WalFlags::NONE;
    assert_eq!(flags.as_byte(), 0);
    assert!(!flags.contains(WalFlags::COMMIT_MARKER));

    flags.set(WalFlags::COMMIT_MARKER);
    assert!(flags.contains(WalFlags::COMMIT_MARKER));
    assert!(!flags.contains(WalFlags::ABORT_MARKER));

    flags.set(WalFlags::COMPRESSED);
    assert!(flags.contains(WalFlags::COMMIT_MARKER));
    assert!(flags.contains(WalFlags::COMPRESSED));

    flags.clear(WalFlags::COMMIT_MARKER);
    assert!(!flags.contains(WalFlags::COMMIT_MARKER));
    assert!(flags.contains(WalFlags::COMPRESSED));

    // Test union
    let combined = WalFlags::COMMIT_MARKER.union(WalFlags::CHECKPOINT_MARKER);
    assert!(combined.contains(WalFlags::COMMIT_MARKER));
    assert!(combined.contains(WalFlags::CHECKPOINT_MARKER));
    assert!(!combined.contains(WalFlags::ABORT_MARKER));

    // Test from_byte
    let restored = WalFlags::from_byte(combined.as_byte());
    assert_eq!(restored, combined);
}

#[test]
fn test_commit_abort_markers() {
    // Test commit marker
    let commit_marker = WALEntry::commit_marker(42);
    assert_eq!(commit_marker.txn_id, 42);
    assert!(commit_marker.is_commit_marker());
    assert!(!commit_marker.is_abort_marker());
    assert!(commit_marker.flags.contains(WalFlags::COMMIT_MARKER));

    // Test abort marker
    let abort_marker = WALEntry::abort_marker(43);
    assert_eq!(abort_marker.txn_id, 43);
    assert!(!abort_marker.is_commit_marker());
    assert!(abort_marker.is_abort_marker());
    assert!(abort_marker.flags.contains(WalFlags::ABORT_MARKER));

    // Test regular commit (without marker flag)
    let regular_commit = WALEntry::commit(44);
    assert!(regular_commit.is_commit_marker()); // Still recognized via operation type

    // Test regular rollback (without marker flag)
    let regular_rollback = WALEntry::rollback(45);
    assert!(regular_rollback.is_abort_marker()); // Still recognized via operation type
}

#[test]
fn test_previous_lsn_chaining() {
    let dir = tempdir().unwrap();
    let wal_path = dir.path().join("wal");

    let wal = WALManager::new(&wal_path, SyncMode::Full).unwrap();

    // Initial previous_lsn should be 0
    assert_eq!(wal.previous_lsn(), 0);

    // Add entries and verify chaining
    let entry1 = WALEntry::new(1, "test".to_string(), 1, WALOperationType::Insert, vec![1]);
    let lsn1 = wal.append_entry(entry1).unwrap();
    assert_eq!(lsn1, 1);
    assert_eq!(wal.previous_lsn(), 1);

    let entry2 = WALEntry::new(1, "test".to_string(), 2, WALOperationType::Insert, vec![2]);
    let lsn2 = wal.append_entry(entry2).unwrap();
    assert_eq!(lsn2, 2);
    assert_eq!(wal.previous_lsn(), 2);

    // Commit both transactions so they show up in two-phase replay
    wal.write_commit_marker(1).unwrap();

    // Verify entries have correct previous_lsn when replayed
    let mut entries = Vec::new();
    let mut commit_markers = Vec::new();
    wal.replay_two_phase(0, |entry| {
        if entry.is_commit_marker() {
            commit_markers.push((entry.lsn, entry.previous_lsn));
        } else {
            entries.push((entry.lsn, entry.previous_lsn));
        }
        Ok(())
    })
    .unwrap();

    // Two data entries
    assert_eq!(entries.len(), 2);
    // First entry's previous_lsn is 0 (initial)
    assert_eq!(entries[0], (1, 0));
    // Second entry's previous_lsn is 1 (links to first)
    assert_eq!(entries[1], (2, 1));
    // Commit marker is also passed to callback
    assert_eq!(commit_markers.len(), 1);

    wal.close().unwrap();
}

#[test]
fn test_checkpoint_metadata() {
    let dir = tempdir().unwrap();
    let checkpoint_path = dir.path().join("checkpoint.meta");

    let checkpoint = CheckpointMetadata {
        wal_file: "wal-test.log".to_string(),
        previous_wal_file: Some("wal-prev.log".to_string()),
        lsn: 12345,
        timestamp: 1234567890,
        is_consistent: true,
        active_transactions: vec![1, 2, 3],
        committed_transactions: vec![
            CommittedTxnInfo {
                txn_id: 10,
                commit_lsn: 100,
            },
            CommittedTxnInfo {
                txn_id: 20,
                commit_lsn: 200,
            },
        ],
    };

    checkpoint.write_to_file(&checkpoint_path).unwrap();

    let loaded = CheckpointMetadata::read_from_file(&checkpoint_path).unwrap();
    assert_eq!(loaded.wal_file, "wal-test.log");
    assert_eq!(loaded.previous_wal_file, Some("wal-prev.log".to_string()));
    assert_eq!(loaded.lsn, 12345);
    assert!(loaded.is_consistent);
    assert_eq!(loaded.active_transactions, vec![1, 2, 3]);
    assert_eq!(loaded.committed_transactions.len(), 2);
    assert_eq!(loaded.committed_transactions[0].txn_id, 10);
    assert_eq!(loaded.committed_transactions[0].commit_lsn, 100);
    assert_eq!(loaded.committed_transactions[1].txn_id, 20);
    assert_eq!(loaded.committed_transactions[1].commit_lsn, 200);
}

#[test]
fn test_checkpoint_metadata_no_previous_wal() {
    let dir = tempdir().unwrap();
    let checkpoint_path = dir.path().join("checkpoint.meta");

    // Test with no previous WAL file and no committed transactions
    let checkpoint = CheckpointMetadata {
        wal_file: "wal-current.log".to_string(),
        previous_wal_file: None,
        lsn: 999,
        timestamp: 9999999,
        is_consistent: false,
        active_transactions: vec![],
        committed_transactions: vec![],
    };

    checkpoint.write_to_file(&checkpoint_path).unwrap();

    let loaded = CheckpointMetadata::read_from_file(&checkpoint_path).unwrap();
    assert_eq!(loaded.wal_file, "wal-current.log");
    assert_eq!(loaded.previous_wal_file, None);
    assert_eq!(loaded.lsn, 999);
    assert!(!loaded.is_consistent);
    assert!(loaded.active_transactions.is_empty());
    assert!(loaded.committed_transactions.is_empty());
}

#[test]
fn test_wal_manager_creation() {
    let dir = tempdir().unwrap();
    let wal_path = dir.path().join("wal");

    let wal = WALManager::new(&wal_path, SyncMode::Normal).unwrap();
    assert!(wal.is_running());
    assert_eq!(wal.current_lsn(), 0);

    wal.close().unwrap();
    assert!(!wal.is_running());
}

#[test]
fn test_wal_manager_append_entry() {
    let dir = tempdir().unwrap();
    let wal_path = dir.path().join("wal");

    let wal = WALManager::new(&wal_path, SyncMode::Full).unwrap();

    let entry = WALEntry::new(
        1,
        "test".to_string(),
        100,
        WALOperationType::Insert,
        vec![1, 2, 3],
    );

    let lsn = wal.append_entry(entry).unwrap();
    assert_eq!(lsn, 1);

    let entry2 = WALEntry::commit(1);
    let lsn2 = wal.append_entry(entry2).unwrap();
    assert_eq!(lsn2, 2);

    wal.close().unwrap();
}

#[test]
fn test_wal_manager_replay() {
    let dir = tempdir().unwrap();
    let wal_path = dir.path().join("wal");

    // Write some entries
    {
        let wal = WALManager::new(&wal_path, SyncMode::Full).unwrap();

        for i in 1..=5 {
            let entry = WALEntry::new(
                i,
                format!("table_{}", i),
                i * 100,
                WALOperationType::Insert,
                vec![i as u8],
            );
            wal.append_entry(entry).unwrap();
            // Commit each transaction so it shows up in two-phase replay
            wal.write_commit_marker(i).unwrap();
        }

        wal.close().unwrap();
    }

    // Replay entries using two-phase recovery
    {
        let wal = WALManager::new(&wal_path, SyncMode::Full).unwrap();

        let mut data_count = 0;
        let mut commit_count = 0;
        wal.replay_two_phase(0, |entry| {
            assert!(entry.lsn > 0);
            if entry.is_commit_marker() {
                commit_count += 1;
            } else {
                data_count += 1;
                assert!(!entry.table_name.is_empty());
            }
            Ok(())
        })
        .unwrap();

        assert_eq!(data_count, 5);
        assert_eq!(commit_count, 5); // 5 commit markers for 5 transactions
    }
}

#[test]
fn test_wal_manager_checkpoint() {
    let dir = tempdir().unwrap();
    let wal_path = dir.path().join("wal");

    let wal = WALManager::new(&wal_path, SyncMode::Full).unwrap();

    // Add some entries
    for i in 1..=3 {
        let entry = WALEntry::new(
            i,
            "test".to_string(),
            i * 10,
            WALOperationType::Insert,
            vec![],
        );
        wal.append_entry(entry).unwrap();
    }

    // Create checkpoint
    wal.create_checkpoint(vec![]).unwrap();

    // Verify checkpoint file exists
    let checkpoint_path = wal_path.join("checkpoint.meta");
    assert!(checkpoint_path.exists());

    wal.close().unwrap();
}

fn catalog_record() -> WALEntry {
    WALEntry::new(
        crate::storage::mvcc::persistence::DDL_TXN_ID,
        "t".to_string(),
        0,
        WALOperationType::CreateTable,
        vec![1, 2, 3],
    )
}

#[test]
fn a_unit_is_written_and_synced_with_what_was_buffered_before_it() {
    let dir = tempdir().unwrap();
    let wal = WALManager::new(dir.path().join("wal"), SyncMode::Normal).unwrap();

    wal.append_entry(WALEntry::new(
        1,
        "t".to_string(),
        1,
        WALOperationType::Insert,
        vec![],
    ))
    .unwrap();
    assert_eq!(
        wal.current_file_position.load(Ordering::Relaxed),
        0,
        "a row stays in the buffer"
    );

    let lsns = wal
        .append_unit(
            vec![
                catalog_record(),
                WALEntry::commit_marker(crate::storage::mvcc::persistence::DDL_TXN_ID),
            ],
            true,
        )
        .unwrap();
    assert_eq!(lsns, [2, 3], "the unit follows the buffered row");
    let after = wal.current_file_position.load(Ordering::Relaxed);
    assert!(after > 0, "the row and the unit are written");
    assert_eq!(wal.synced_position.load(Ordering::Relaxed), after);
    wal.close().unwrap();
}

#[test]
fn the_cut_is_the_last_record_taken_and_a_record_after_it_survives_the_truncation() {
    let dir = tempdir().unwrap();
    let wal_path = dir.path().join("wal");
    let wal = WALManager::new(&wal_path, SyncMode::Normal).unwrap();
    let row = |txn: i64, row_id: i64| {
        WALEntry::new(
            txn,
            "t".to_string(),
            row_id,
            WALOperationType::Insert,
            vec![],
        )
    };

    wal.append_entry(row(1, 1)).unwrap();
    wal.write_commit_marker(1).unwrap();
    let cut = wal.checkpoint_cut().unwrap();
    assert_eq!(cut, 2, "two records were taken before the cut");

    wal.append_entry(row(2, 2)).unwrap();
    wal.write_commit_marker(2).unwrap();
    wal.append_unit(
        vec![
            catalog_record(),
            WALEntry::commit_marker(crate::storage::mvcc::persistence::DDL_TXN_ID),
        ],
        true,
    )
    .unwrap();
    wal.publish_checkpoint(cut, vec![]).unwrap();
    wal.truncate_wal(cut).unwrap();
    wal.close().unwrap();

    let reopened = WALManager::new(&wal_path, SyncMode::Normal).unwrap();
    let mut replayed = Vec::new();
    reopened
        .replay_two_phase(0, |entry| {
            replayed.push((entry.txn_id, entry.operation, entry.row_id));
            Ok(())
        })
        .unwrap();
    assert!(
        replayed.contains(&(2, WALOperationType::Insert, 2)),
        "the row committed after the cut is replayed: {:?}",
        replayed
    );
    assert!(
        replayed.iter().any(
            |(txn, op, _)| *txn == crate::storage::mvcc::persistence::DDL_TXN_ID
                && *op == WALOperationType::CreateTable
        ),
        "the catalog copy is replayed: {:?}",
        replayed
    );
    assert!(
        !replayed.contains(&(1, WALOperationType::Insert, 1)),
        "the row before the cut is behind the boundary: {:?}",
        replayed
    );
    reopened.close().unwrap();
}

#[test]
fn test_wal_manager_sync_modes() {
    let dir = tempdir().unwrap();

    // Test SyncMode::None
    {
        let wal_path = dir.path().join("wal_none");
        let wal = WALManager::new(&wal_path, SyncMode::None).unwrap();
        assert!(!wal.should_sync(WALOperationType::Commit));
        assert!(!wal.should_sync(WALOperationType::Insert));
        wal.close().unwrap();
    }

    // Test SyncMode::Full
    {
        let wal_path = dir.path().join("wal_full");
        let wal = WALManager::new(&wal_path, SyncMode::Full).unwrap();
        assert!(wal.should_sync(WALOperationType::Commit));
        assert!(wal.should_sync(WALOperationType::Rollback));
        assert!(wal.should_sync(WALOperationType::CreateTable));
        // DML entries must NOT fsync individually: durability is
        // established by the commit-marker sync.
        assert!(!wal.should_sync(WALOperationType::Insert));
        wal.close().unwrap();
    }
}

#[test]
fn test_wal_manager_multiple_operations() {
    let dir = tempdir().unwrap();
    let wal_path = dir.path().join("wal");

    let wal = WALManager::new(&wal_path, SyncMode::Full).unwrap();

    // Transaction 1
    let insert = WALEntry::new(
        1,
        "users".to_string(),
        1,
        WALOperationType::Insert,
        vec![1, 2, 3],
    );
    let lsn1 = wal.append_entry(insert).unwrap();

    let update = WALEntry::new(
        1,
        "users".to_string(),
        1,
        WALOperationType::Update,
        vec![4, 5, 6],
    );
    let lsn2 = wal.append_entry(update).unwrap();

    let commit = WALEntry::commit(1);
    let lsn3 = wal.append_entry(commit).unwrap();

    assert_eq!(lsn1, 1);
    assert_eq!(lsn2, 2);
    assert_eq!(lsn3, 3);

    // Transaction 2
    let insert2 = WALEntry::new(
        2,
        "orders".to_string(),
        100,
        WALOperationType::Insert,
        vec![],
    );
    let lsn4 = wal.append_entry(insert2).unwrap();

    let rollback = WALEntry::rollback(2);
    let lsn5 = wal.append_entry(rollback).unwrap();

    assert_eq!(lsn4, 4);
    assert_eq!(lsn5, 5);

    wal.close().unwrap();
}

#[test]
fn test_wal_ddl_operations() {
    let dir = tempdir().unwrap();
    let wal_path = dir.path().join("wal");

    let wal = WALManager::new(&wal_path, SyncMode::Normal).unwrap();

    // A schema change goes in as a unit with its marker, synced in
    // Normal mode; alone it is refused
    let create_table = || {
        WALEntry::new(
            crate::storage::mvcc::persistence::DDL_TXN_ID,
            "new_table".to_string(),
            0,
            WALOperationType::CreateTable,
            vec![],
        )
    };
    assert!(wal.append_entry(create_table()).is_err());

    let lsns = wal
        .append_unit(
            vec![
                create_table(),
                WALEntry::commit_marker(crate::storage::mvcc::persistence::DDL_TXN_ID),
            ],
            false,
        )
        .unwrap();
    assert_eq!(lsns, [1, 2]);
    assert_eq!(
        wal.synced_position.load(Ordering::Relaxed),
        wal.current_file_position.load(Ordering::Relaxed)
    );

    wal.close().unwrap();
}

#[test]
fn test_scan_wal_finds_the_valid_end() {
    let dir = tempdir().unwrap();
    let wal_path = dir.path().join("wal");

    // Create WAL with entries
    {
        let wal = WALManager::new(&wal_path, SyncMode::Full).unwrap();

        for i in 1..=10 {
            let entry = WALEntry::new(
                i,
                "test".to_string(),
                i * 10,
                WALOperationType::Insert,
                vec![],
            );
            wal.append_entry(entry).unwrap();
        }

        wal.close().unwrap();
    }

    // Find WAL file and check last LSN
    let mut wal_files: Vec<_> = fs::read_dir(&wal_path)
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| {
            let name = e.file_name().to_string_lossy().to_string();
            name.starts_with("wal-") && name.ends_with(".log")
        })
        .collect();

    assert!(!wal_files.is_empty());
    wal_files.sort_by_key(|e| e.file_name());

    let path = wal_files.last().unwrap().path();
    let mut room = WAL_INDEX_BYTES;
    let scanned = scan_wal(&mut File::open(&path).unwrap(), &mut room, |_, _| {}).unwrap();
    assert_eq!(scanned.last_lsn, 10);
    assert_eq!(scanned.valid_end, fs::metadata(&path).unwrap().len());
    assert_eq!(scanned.index.map(|index| index.records.len()), Some(10));
    let unkept = scan_wal(&mut File::open(&path).unwrap(), &mut 0, |_, _| {}).unwrap();
    assert!(unkept.index.is_none(), "a scan without room keeps no index");
    let ten = 10 * std::mem::size_of::<(u64, u64)>();
    let mut exact = ten;
    let fitted = scan_wal(&mut File::open(&path).unwrap(), &mut exact, |_, _| {}).unwrap();
    assert!(
        fitted.index.is_some(),
        "an index that fits its room exactly is kept"
    );
    assert_eq!(exact, 0, "and takes all of it");
    let mut short = ten - 1;
    let unfitted = scan_wal(&mut File::open(&path).unwrap(), &mut short, |_, _| {}).unwrap();
    assert!(unfitted.index.is_none(), "one byte short keeps none");
    assert_eq!(short, ten - 1, "and takes nothing");
}

#[test]
fn a_replay_past_its_room_reads_the_files_through_again() {
    let dir = tempdir().unwrap();
    let wal_path = dir.path().join("wal");
    let config = PersistenceConfig {
        wal_max_size: 300,
        ..Default::default()
    };
    let insert =
        |txn: i64, row: i64| WALEntry::new(txn, "t".into(), row, WALOperationType::Insert, vec![1]);
    {
        let wal = WALManager::with_config(&wal_path, SyncMode::Full, Some(&config)).unwrap();
        for txn in 1..=6 {
            wal.append_entry(insert(txn, txn * 10)).unwrap();
            wal.append_entry(insert(txn, txn * 10 + 1)).unwrap();
            match txn {
                3 => wal.write_abort_marker(txn).map(|_| ()).unwrap(),
                5 => {}
                _ => wal.write_commit_marker(txn).map(|_| ()).unwrap(),
            }
            wal.maybe_rotate().unwrap();
        }
        wal.close().unwrap();
    }
    assert!(
        wal_file_names(&wal_path).len() > 2,
        "the log spans several files"
    );

    let replay = |room: usize, drop_kept: bool| {
        let wal = WALManager::with_config_unread(&wal_path, SyncMode::Full, Some(&config)).unwrap();
        wal.cut_torn_tail().unwrap();
        if drop_kept && let Some((_, scanned)) = wal.current_scan.lock().as_mut() {
            scanned.index = None;
        }
        let mut rows = Vec::new();
        wal.replay_within(0, room, |entry| {
            if !entry.is_commit_marker() {
                rows.push(entry.row_id);
            }
            Ok(())
        })
        .unwrap();
        wal.close().unwrap();
        rows
    };
    for (room, drop_kept) in [
        (WAL_INDEX_BYTES, false),
        (0, false),
        (64, false),
        (WAL_INDEX_BYTES, true),
    ] {
        assert_eq!(
            replay(room, drop_kept),
            vec![10, 11, 20, 21, 40, 41, 60, 61],
            "room {room}, the kept scan's index dropped: {drop_kept}"
        );
    }
}

#[test]
fn a_replay_reads_no_file_its_boundary_covers() {
    use crate::storage::failpoints::persistence::WAL_SCAN_READ_FAIL;

    let _guard = crate::storage::failpoints::guard();
    let dir = tempdir().unwrap();
    let wal_path = dir.path().join("wal");
    let insert = |txn: i64| WALEntry::new(txn, "t".into(), txn, WALOperationType::Insert, vec![1]);
    let covered_end = {
        let wal = WALManager::new(&wal_path, SyncMode::Full).unwrap();
        for txn in 1..=3 {
            wal.append_entry(insert(txn)).unwrap();
            wal.write_commit_marker(txn).unwrap();
        }
        let covered_end = wal.current_lsn();
        wal.start_file_for_checkpoint().unwrap();
        wal.start_file_for_checkpoint().unwrap();
        assert_eq!(
            wal_file_names(&wal_path).len(),
            2,
            "a file holding no record is not followed by another"
        );
        wal.append_entry(insert(4)).unwrap();
        wal.write_commit_marker(4).unwrap();
        wal.close().unwrap();
        covered_end
    };
    // A scan of the covered file would have to look past a damaged record
    let covered = wal_path.join(&wal_file_names(&wal_path)[0]);
    let mut bytes = fs::read(&covered).unwrap();
    bytes[40] ^= 0xFF;
    fs::write(&covered, &bytes).unwrap();

    let wal = WALManager::new(&wal_path, SyncMode::Full).unwrap();
    WAL_SCAN_READ_FAIL.store(true, Ordering::Release);
    let mut rows = Vec::new();
    let replayed = wal.replay_two_phase(covered_end, |entry| {
        if !entry.is_commit_marker() {
            rows.push(entry.row_id);
        }
        Ok(())
    });
    WAL_SCAN_READ_FAIL.store(false, Ordering::Release);
    replayed.unwrap();
    assert_eq!(rows, vec![4]);
    wal.close().unwrap();
}

#[test]
fn a_replay_reads_the_records_appended_after_the_torn_tail_cut() {
    let dir = tempdir().unwrap();
    let wal_path = dir.path().join("wal");
    let insert = |txn: i64| WALEntry::new(txn, "t".into(), txn, WALOperationType::Insert, vec![1]);
    {
        let wal = WALManager::new(&wal_path, SyncMode::Full).unwrap();
        for txn in 1..=3 {
            wal.append_entry(insert(txn)).unwrap();
            wal.write_commit_marker(txn).unwrap();
        }
        wal.close().unwrap();
    }
    let wal = WALManager::with_config_unread(&wal_path, SyncMode::Full, None).unwrap();
    wal.cut_torn_tail().unwrap();
    assert_eq!((wal.current_lsn(), wal.previous_lsn()), (6, 6));
    wal.append_entry(insert(4)).unwrap();
    wal.write_commit_marker(4).unwrap();

    let mut rows = Vec::new();
    wal.replay_two_phase(0, |entry| {
        if !entry.is_commit_marker() {
            rows.push(entry.row_id);
        }
        Ok(())
    })
    .unwrap();
    assert_eq!(
        rows,
        vec![1, 2, 3, 4],
        "the record appended after the cut replays"
    );
    wal.close().unwrap();
}

#[test]
fn records_and_a_magic_across_the_reads_of_the_file_are_read_whole() {
    let record = |lsn: u64, len: usize| {
        let mut state = lsn as u32 | 1;
        let data = (0..len)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                state as u8
            })
            .collect();
        let entry = WALEntry::new(lsn as i64, "t".into(), 1, WALOperationType::Insert, data);
        let mut bytes = entry.encode();
        WALEntry::stamp_lsns(&mut bytes, lsn, lsn - 1);
        bytes
    };
    let mut bytes = record(1, 64);
    bytes[40] ^= 0xFF;
    bytes.resize(WAL_READ_CHUNK - 2, 0);
    let mut ends = Vec::new();
    for (lsn, len) in [(2, 100), (3, WAL_READ_CHUNK * 3 / 2), (4, 100)] {
        bytes.extend(record(lsn, len));
        ends.push((lsn, bytes.len() as u64));
    }
    let dir = tempdir().unwrap();
    let path = dir.path().join("wal-0.log");
    fs::write(&path, &bytes).unwrap();

    let mut file = File::open(&path).unwrap();
    let mut records = WalRecords::new(&mut file).unwrap();
    let mut read = Vec::new();
    while let Some(record) = records.next().unwrap() {
        assert!(
            WALEntry::decode(
                record.lsn,
                record.previous_lsn,
                record.flags,
                records.body()
            )
            .is_ok(),
            "record {} decodes",
            record.lsn
        );
        read.push((record.lsn, record.end));
    }
    assert_eq!(
        read, ends,
        "the records after the damaged one, where they end"
    );
    assert_eq!(records.damaged, 1);
}

#[test]
fn a_scan_says_where_the_bytes_it_passed_over_lie() {
    let record = |lsn: u64| {
        let entry = WALEntry::new(
            lsn as i64,
            "t".into(),
            1,
            WALOperationType::Insert,
            vec![lsn as u8; 40],
        );
        let mut bytes = entry.encode();
        WALEntry::stamp_lsns(&mut bytes, lsn, lsn - 1);
        bytes
    };
    let len = record(1).len() as u64;
    let scan = |damaged: &[u64]| {
        let mut bytes = Vec::new();
        for lsn in 1..=6 {
            let mut one = record(lsn);
            if damaged.contains(&lsn) {
                one[40] ^= 0xFF;
            }
            bytes.extend(one);
        }
        let dir = tempdir().unwrap();
        let path = dir.path().join("wal-0.log");
        fs::write(&path, &bytes).unwrap();
        scan_wal(&mut File::open(&path).unwrap(), &mut 0, |_, _| {}).unwrap()
    };

    let whole = scan(&[]);
    assert_eq!((whole.passed_over, whole.places), (None, 0));

    let middle = scan(&[3, 5]);
    assert_eq!(
        middle.passed_over,
        Some(PassedOver {
            offset: 2 * len,
            bytes: len,
            after: Some(2),
            until: 4,
        })
    );
    assert_eq!(middle.places, 2);

    let start = scan(&[1, 2]);
    assert_eq!(
        start.passed_over,
        Some(PassedOver {
            offset: 0,
            bytes: 2 * len,
            after: None,
            until: 3,
        })
    );
    assert_eq!(start.places, 1);

    let end = scan(&[6]);
    assert_eq!((end.passed_over, end.places), (None, 0));
    assert_eq!((end.damaged, end.valid_end), (1, 5 * len));
}

fn wal_file_names(wal_path: &Path) -> Vec<String> {
    let mut names: Vec<String> = fs::read_dir(wal_path)
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.file_name().to_string_lossy().to_string())
        .filter(|n| (n.starts_with("wal-") || n.starts_with("wal_")) && n.ends_with(".log"))
        .collect();
    names.sort_by_key(|n| WALManager::extract_lsn_from_filename(n).unwrap_or(0));
    names
}

#[test]
fn a_truncation_starts_a_new_file_and_the_old_one_goes_at_the_next_covering_one() {
    let dir = tempdir().unwrap();
    let wal_path = dir.path().join("wal");
    let wal = WALManager::new(&wal_path, SyncMode::Full).unwrap();
    for i in 1..=10 {
        let entry = WALEntry::new(
            i,
            "test_table".to_string(),
            i * 10,
            WALOperationType::Insert,
            vec![i as u8],
        );
        wal.append_entry(entry).unwrap();
        wal.write_commit_marker(i).unwrap();
    }
    let first = wal_file_names(&wal_path);
    assert_eq!(first.len(), 1);
    let size_before = fs::metadata(wal_path.join(&first[0])).unwrap().len();

    // The boundary is published first, as the checkpoint does; the
    // truncation then leaves the old file whole and starts a new one
    // named by the last record the old file holds
    wal.publish_checkpoint(10, vec![]).unwrap();
    wal.truncate_wal(10).unwrap();
    let after = wal_file_names(&wal_path);
    assert_eq!(after, vec![first[0].clone(), wal.current_wal_file()]);
    assert!(
        wal.current_wal_file().contains("-lsn-20."),
        "the new file is named by the last record: {}",
        wal.current_wal_file()
    );
    assert_eq!(
        fs::metadata(wal_path.join(&first[0])).unwrap().len(),
        size_before,
        "the old file is not rewritten"
    );
    assert_eq!(fs::metadata(wal_path.join(&after[1])).unwrap().len(), 0);

    // Recovery replays the old file's tail above the boundary only
    let mut data_count = 0;
    let mut commit_count = 0;
    let mut min_lsn = u64::MAX;
    wal.replay_two_phase(0, |entry| {
        if entry.is_commit_marker() {
            commit_count += 1;
        } else {
            data_count += 1;
        }
        min_lsn = min_lsn.min(entry.lsn);
        Ok(())
    })
    .unwrap();
    assert_eq!(data_count, 5);
    assert_eq!(commit_count, 5);
    assert!(min_lsn > 10);

    // A record after the truncation chains to the old file's last one
    // and lands in the new file
    wal.append_entry(WALEntry::new(
        11,
        "test_table".to_string(),
        110,
        WALOperationType::Insert,
        vec![],
    ))
    .unwrap();
    wal.write_commit_marker(11).unwrap();
    assert!(fs::metadata(wal_path.join(&after[1])).unwrap().len() > 0);

    // The next truncation covering the old file removes it, and a
    // file starting at the boundary is left alone
    wal.publish_checkpoint(20, vec![]).unwrap();
    wal.truncate_wal(20).unwrap();
    assert_eq!(wal_file_names(&wal_path), vec![after[1].clone()]);
    assert_eq!(wal.current_wal_file(), after[1]);
    wal.close().unwrap();
}

#[test]
fn a_truncation_covering_every_record_leaves_nothing_to_replay() {
    let dir = tempdir().unwrap();
    let wal_path = dir.path().join("wal");
    let wal = WALManager::new(&wal_path, SyncMode::Full).unwrap();
    for i in 1..=5 {
        let entry = WALEntry::new(
            i,
            "test".to_string(),
            i * 10,
            WALOperationType::Insert,
            vec![],
        );
        wal.append_entry(entry).unwrap();
        wal.write_commit_marker(i).unwrap();
    }
    wal.publish_checkpoint(10, vec![]).unwrap();
    wal.truncate_wal(10).unwrap();

    let mut count = 0;
    wal.replay_two_phase(0, |_entry| {
        count += 1;
        Ok(())
    })
    .unwrap();
    assert_eq!(count, 0);
    assert!(wal.current_wal_file().contains("-lsn-10."));
    assert_eq!(wal.current_lsn(), 10);
    wal.close().unwrap();
}

#[test]
fn a_record_buffered_before_the_swap_stays_in_the_old_file_and_is_synced_there() {
    let dir = tempdir().unwrap();
    let wal_path = dir.path().join("wal");
    let wal = WALManager::new(&wal_path, SyncMode::Normal).unwrap();
    // Normal mode: a lone record sits in the buffer, no sync of its own
    wal.append_entry(WALEntry::new(
        1,
        "t".to_string(),
        1,
        WALOperationType::Insert,
        vec![],
    ))
    .unwrap();
    let old = wal.current_wal_file();
    assert_eq!(fs::metadata(wal_path.join(&old)).unwrap().len(), 0);

    wal.publish_checkpoint(1, vec![]).unwrap();
    wal.truncate_wal(1).unwrap();
    let old_len = fs::metadata(wal_path.join(&old)).unwrap().len();
    assert!(old_len > 0, "the swap drains the buffer into the old file");
    assert_eq!(
        fs::metadata(wal_path.join(wal.current_wal_file()))
            .unwrap()
            .len(),
        0
    );
    assert!(wal.current_wal_file().contains("-lsn-1."));
    wal.close().unwrap();
}

#[test]
fn test_two_phase_recovery_committed() {
    let dir = tempdir().unwrap();
    let wal_path = dir.path().join("wal");

    // Create WAL with committed transaction
    {
        let wal = WALManager::new(&wal_path, SyncMode::Full).unwrap();

        // Transaction 1: Insert entries and commit
        let entry1 = WALEntry::new(
            1, // txn_id
            "test".to_string(),
            100,
            WALOperationType::Insert,
            vec![1, 2, 3],
        );
        wal.append_entry(entry1).unwrap();

        let entry2 = WALEntry::new(
            1, // same txn_id
            "test".to_string(),
            101,
            WALOperationType::Insert,
            vec![4, 5, 6],
        );
        wal.append_entry(entry2).unwrap();

        // Write commit marker for transaction 1
        wal.write_commit_marker(1).unwrap();

        wal.close().unwrap();
    }

    // Replay using two-phase recovery
    {
        let wal = WALManager::new(&wal_path, SyncMode::Full).unwrap();

        let mut applied_entries = Vec::new();
        let mut commit_count = 0;
        let result = wal
            .replay_two_phase(0, |entry| {
                if entry.is_commit_marker() {
                    commit_count += 1;
                } else {
                    applied_entries.push(entry.row_id);
                }
                Ok(())
            })
            .unwrap();

        // Both data entries should be applied (transaction was committed)
        assert_eq!(applied_entries.len(), 2);
        assert_eq!(applied_entries, vec![100, 101]);
        // Commit marker should also be passed to callback
        assert_eq!(commit_count, 1);
        assert_eq!(result.committed_transactions, 1);
        assert_eq!(result.aborted_transactions, 0);
        assert_eq!(result.applied_entries, 2);
        assert_eq!(result.skipped_entries, 0);

        wal.close().unwrap();
    }
}

#[test]
fn test_two_phase_recovery_uncommitted() {
    let dir = tempdir().unwrap();
    let wal_path = dir.path().join("wal");

    // Create WAL with uncommitted transaction (no commit marker)
    {
        let wal = WALManager::new(&wal_path, SyncMode::Full).unwrap();

        // Transaction 1: Insert entries but DON'T commit (simulating crash)
        let entry1 = WALEntry::new(
            1, // txn_id
            "test".to_string(),
            100,
            WALOperationType::Insert,
            vec![1, 2, 3],
        );
        wal.append_entry(entry1).unwrap();

        let entry2 = WALEntry::new(
            1, // same txn_id
            "test".to_string(),
            101,
            WALOperationType::Insert,
            vec![4, 5, 6],
        );
        wal.append_entry(entry2).unwrap();

        // NO commit marker - simulating crash before commit

        wal.close().unwrap();
    }

    // Replay using two-phase recovery
    {
        let wal = WALManager::new(&wal_path, SyncMode::Full).unwrap();

        let mut applied_entries = Vec::new();
        let result = wal
            .replay_two_phase(0, |entry| {
                applied_entries.push(entry.row_id);
                Ok(())
            })
            .unwrap();

        // No entries should be applied (transaction was in-doubt/uncommitted)
        assert_eq!(applied_entries.len(), 0);
        assert_eq!(result.committed_transactions, 0);
        assert_eq!(result.aborted_transactions, 0);
        assert_eq!(result.applied_entries, 0);
        assert_eq!(result.skipped_entries, 2); // Both entries skipped

        wal.close().unwrap();
    }
}

#[test]
fn test_two_phase_recovery_aborted() {
    let dir = tempdir().unwrap();
    let wal_path = dir.path().join("wal");

    // Create WAL with explicitly aborted transaction
    {
        let wal = WALManager::new(&wal_path, SyncMode::Full).unwrap();

        // Transaction 1: Insert entries then abort
        let entry1 = WALEntry::new(
            1, // txn_id
            "test".to_string(),
            100,
            WALOperationType::Insert,
            vec![1, 2, 3],
        );
        wal.append_entry(entry1).unwrap();

        // Write abort marker for transaction 1
        wal.write_abort_marker(1).unwrap();

        wal.close().unwrap();
    }

    // Replay using two-phase recovery
    {
        let wal = WALManager::new(&wal_path, SyncMode::Full).unwrap();

        let mut applied_entries = Vec::new();
        let result = wal
            .replay_two_phase(0, |entry| {
                applied_entries.push(entry.row_id);
                Ok(())
            })
            .unwrap();

        // No entries should be applied (transaction was aborted)
        assert_eq!(applied_entries.len(), 0);
        assert_eq!(result.committed_transactions, 0);
        assert_eq!(result.aborted_transactions, 1);
        assert_eq!(result.applied_entries, 0);
        assert_eq!(result.skipped_entries, 1); // Entry skipped

        wal.close().unwrap();
    }
}

#[test]
fn test_two_phase_recovery_mixed_transactions() {
    let dir = tempdir().unwrap();
    let wal_path = dir.path().join("wal");

    // Create WAL with mixed transactions
    {
        let wal = WALManager::new(&wal_path, SyncMode::Full).unwrap();

        // Transaction 1: Committed
        let entry1 = WALEntry::new(
            1,
            "test".to_string(),
            100,
            WALOperationType::Insert,
            vec![1],
        );
        wal.append_entry(entry1).unwrap();
        wal.write_commit_marker(1).unwrap();

        // Transaction 2: Aborted
        let entry2 = WALEntry::new(
            2,
            "test".to_string(),
            200,
            WALOperationType::Insert,
            vec![2],
        );
        wal.append_entry(entry2).unwrap();
        wal.write_abort_marker(2).unwrap();

        // Transaction 3: Uncommitted (in-doubt)
        let entry3 = WALEntry::new(
            3,
            "test".to_string(),
            300,
            WALOperationType::Insert,
            vec![3],
        );
        wal.append_entry(entry3).unwrap();

        // Transaction 4: Committed
        let entry4 = WALEntry::new(
            4,
            "test".to_string(),
            400,
            WALOperationType::Insert,
            vec![4],
        );
        wal.append_entry(entry4).unwrap();
        wal.write_commit_marker(4).unwrap();

        wal.close().unwrap();
    }

    // Replay using two-phase recovery
    {
        let wal = WALManager::new(&wal_path, SyncMode::Full).unwrap();

        let mut applied_entries = Vec::new();
        let mut commit_markers = Vec::new();
        let result = wal
            .replay_two_phase(0, |entry| {
                if entry.is_commit_marker() {
                    commit_markers.push(entry.txn_id);
                } else {
                    applied_entries.push(entry.row_id);
                }
                Ok(())
            })
            .unwrap();

        // Only transactions 1 and 4 should be applied (data entries)
        assert_eq!(applied_entries.len(), 2);
        assert!(applied_entries.contains(&100)); // from txn 1
        assert!(applied_entries.contains(&400)); // from txn 4
                                                 // Commit markers for txn 1 and 4 should also be passed
        assert_eq!(commit_markers.len(), 2);
        assert!(commit_markers.contains(&1));
        assert!(commit_markers.contains(&4));
        assert_eq!(result.committed_transactions, 2);
        assert_eq!(result.aborted_transactions, 1);
        assert_eq!(result.applied_entries, 2);
        assert_eq!(result.skipped_entries, 2); // txn 2 and txn 3 entries

        wal.close().unwrap();
    }
}

#[test]
fn test_wal_rotation_basic() {
    let dir = tempdir().unwrap();
    let wal_path = dir.path().join("wal");

    // Create WAL with small max size to trigger rotation
    let config = PersistenceConfig {
        wal_max_size: 500, // 500 bytes - very small to trigger rotation
        ..Default::default()
    };

    let wal = WALManager::with_config(&wal_path, SyncMode::Full, Some(&config)).unwrap();

    // Initial state
    assert_eq!(wal.current_sequence(), 0);

    // Write entries that should exceed 500 bytes
    for i in 1..=10 {
        let entry = WALEntry::new(
            i,
            "test_table".to_string(),
            i * 100,
            WALOperationType::Insert,
            vec![0u8; 100], // 100 bytes of data
        );
        wal.append_entry(entry).unwrap();
    }

    // Check if rotation would be needed
    let current_size = wal.current_file_size();
    let initial_file = wal.current_wal_file();

    // Manually trigger rotation check
    let rotated = wal.maybe_rotate().unwrap();

    if rotated {
        // Sequence should have incremented
        assert!(
            wal.current_sequence() > 0,
            "Sequence should increment after rotation"
        );

        // File position should have reset
        assert!(
            wal.current_file_size() < current_size,
            "File position should reset after rotation"
        );

        // New WAL file should have different name
        let new_file = wal.current_wal_file();
        assert_ne!(
            new_file, initial_file,
            "WAL filename should change after rotation"
        );
    }

    wal.close().unwrap();
}

#[test]
fn test_wal_rotation_preserves_data() {
    let dir = tempdir().unwrap();
    let wal_path = dir.path().join("wal");

    // Create WAL with larger max size (avoid multiple rotations during writes)
    let config = PersistenceConfig {
        wal_max_size: 2000, // Large enough for initial writes
        ..Default::default()
    };

    let wal = WALManager::with_config(&wal_path, SyncMode::Full, Some(&config)).unwrap();

    // Write entries before rotation
    for i in 1..=3 {
        let entry = WALEntry::new(
            i,
            "test".to_string(),
            i * 10,
            WALOperationType::Insert,
            vec![0u8; 50],
        );
        wal.append_entry(entry).unwrap();
        wal.write_commit_marker(i).unwrap();
    }

    // Count files before rotation
    let files_before: Vec<_> = std::fs::read_dir(&wal_path)
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_name().to_string_lossy().ends_with(".log"))
        .collect();

    let initial_file = wal.current_wal_file();

    // Force rotation by temporarily modifying the position
    // (in production, this would happen naturally when file exceeds max_wal_size)
    wal.current_file_position
        .store(wal.max_file_size() + 1, Ordering::Release);
    wal.maybe_rotate().unwrap();

    // Verify rotation occurred
    let new_file = wal.current_wal_file();
    assert_ne!(
        initial_file, new_file,
        "WAL file should have changed after rotation"
    );

    // Write more entries after rotation
    for i in 4..=6 {
        let entry = WALEntry::new(
            i,
            "test".to_string(),
            i * 10,
            WALOperationType::Insert,
            vec![0u8; 50],
        );
        wal.append_entry(entry).unwrap();
        wal.write_commit_marker(i).unwrap();
    }

    // Count files after rotation (should be 2)
    let files_after: Vec<_> = std::fs::read_dir(&wal_path)
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_name().to_string_lossy().ends_with(".log"))
        .collect();

    assert!(
        files_after.len() > files_before.len(),
        "Should have more WAL files after rotation"
    );

    wal.close().unwrap();

    // Reopen and replay - should get all committed entries from BOTH files
    let wal = WALManager::with_config(&wal_path, SyncMode::Full, Some(&config)).unwrap();

    let mut row_ids = Vec::new();
    let mut commit_count = 0;
    let result = wal
        .replay_two_phase(0, |entry| {
            if entry.is_commit_marker() {
                commit_count += 1;
            } else {
                row_ids.push(entry.row_id);
            }
            Ok(())
        })
        .unwrap();

    // Should have all 6 data entries (3 from before rotation + 3 from after)
    assert_eq!(
        row_ids.len(),
        6,
        "Should have 6 entries total from both WAL files"
    );
    assert_eq!(commit_count, 6, "Should have 6 commit markers");
    assert_eq!(
        result.committed_transactions, 6,
        "Should have 6 committed transactions"
    );

    // Verify row IDs are in order (entries from all files)
    let expected: Vec<i64> = (1..=6).map(|i| i * 10).collect();
    assert_eq!(row_ids, expected);

    wal.close().unwrap();
}

#[test]
fn only_a_mode_that_acknowledges_before_the_sync_syncs_what_was_seen() {
    for (mode, syncs) in [
        (SyncMode::None, true),
        (SyncMode::Normal, true),
        (SyncMode::Full, false),
    ] {
        let dir = tempdir().unwrap();
        let wal = WALManager::new(dir.path().join("wal"), mode).unwrap();
        // A row of a commit still on its way, which no reader has seen
        let row = WALEntry::new(1, "t".into(), 1, WALOperationType::Insert, vec![1]);
        let lsn = wal.append_entry(row).unwrap();
        wal.sync_seen_commits().unwrap();
        let synced = wal.synced_lsn.load(Ordering::Acquire);
        assert_eq!(synced == lsn, syncs, "{mode:?}");
        wal.close().unwrap();
    }
}

#[test]
fn test_wal_no_rotation_below_threshold() {
    let dir = tempdir().unwrap();
    let wal_path = dir.path().join("wal");

    // Create WAL with large max size (default)
    let wal = WALManager::new(&wal_path, SyncMode::Full).unwrap();

    // Write a few small entries
    for i in 1..=3 {
        let entry = WALEntry::new(
            i,
            "test".to_string(),
            i * 10,
            WALOperationType::Insert,
            vec![1, 2, 3],
        );
        wal.append_entry(entry).unwrap();
    }

    // Get initial values
    let initial_sequence = wal.current_sequence();
    let initial_file = wal.current_wal_file();

    // Rotation should not occur (file size is below threshold)
    let rotated = wal.maybe_rotate().unwrap();
    assert!(!rotated, "Should not rotate below threshold");

    // Verify nothing changed
    assert_eq!(wal.current_sequence(), initial_sequence);
    assert_eq!(wal.current_wal_file(), initial_file);

    wal.close().unwrap();
}
