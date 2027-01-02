---
layout: doc
title: Persistence
category: Architecture
order: 7
---

# Persistence

Stoolap provides durable storage through a combination of Write-Ahead Logging (WAL) and immutable cold volumes. This architecture ensures data durability while maintaining high performance, even for tables with millions of rows.

## Overview

Stoolap's persistence layer consists of three components:

1. **Write-Ahead Log (WAL)**: Records all changes before they are applied to memory
2. **Cold Volumes**: Immutable columnar storage for sealed historical data
3. **Backup Snapshots**: Optional point-in-time backup files for disaster recovery

This approach provides:
- **Durability**: Changes are persisted before acknowledgment
- **Fast Recovery**: Volumes load in milliseconds instead of seconds
- **Crash Safety**: WAL ensures no committed transactions are lost
- **One Invariant**: For any row_id, the newest source wins. Hot overrides cold. Newer volumes override older volumes.

## Enabling Persistence

To enable persistence, use a `file://` connection string:

```rust
use stoolap::Database;

// In-memory only (no persistence)
let db = Database::open("memory://")?;

// With disk persistence
let db = Database::open("file:///path/to/database")?;
```

Command line:
```bash
# In-memory
stoolap

# With persistence
stoolap --db "file:///path/to/database"
```

## Write-Ahead Log (WAL)

### How WAL Works

1. When a transaction commits, changes are first written to the WAL file
2. The WAL is synced to disk (based on sync_mode)
3. Changes are then applied to the in-memory structures
4. Transaction is acknowledged to the client

This sequence ensures that committed transactions survive crashes.

### WAL Operations

The WAL records these operations:
- **INSERT**: New row insertions
- **UPDATE**: Row modifications
- **DELETE**: Row deletions
- **TRUNCATE**: Bulk row removal
- **CREATE TABLE**: Table creation (DDL)
- **DROP TABLE**: Table deletion (DDL)
- **CREATE INDEX**: Index creation (DDL)
- **DROP INDEX**: Index deletion (DDL)
- **ALTER TABLE**: Schema modifications (ADD/DROP/RENAME/MODIFY COLUMN, RENAME TABLE)
- **CREATE VIEW / DROP VIEW**: View management (DDL)

### WAL Configuration

Configure WAL behavior via the connection string (these settings take effect at database open time and cannot be changed at runtime):

```
file:///path/to/db?sync_mode=normal&wal_flush_trigger=65536
```

Read current values with PRAGMA:

```sql
PRAGMA sync_mode;           -- returns current mode (0, 1, or 2)
PRAGMA wal_flush_trigger;   -- returns current buffer size
```

| Sync Mode | Value | Behavior | Max Data Loss |
|-----------|-------|----------|---------------|
| None | 0 | No fsync. WAL is written to the OS buffer cache only. Data becomes durable at the next checkpoint cycle (every 60s by default) when it is sealed into fsynced volume files. | ~60s (checkpoint interval) |
| Normal | 1 | Fsync WAL at most once per second and on DDL operations. Similar to SQLite WAL mode with `synchronous=NORMAL`. | ~1s |
| Full | 2 | Fsync on every WAL write. Maximum durability at the cost of write throughput. | 0 |

### WAL Files

WAL files are stored in the database directory:
```
/path/to/database/
  wal/
    wal_000001.log
    wal_000002.log
    ...
```

Old WAL files are automatically cleaned up by a checkpoint once every row committed before its boundary is in a volume. Writers may go on meanwhile: their rows stay in the WAL behind the boundary.

## Cold Volumes (Immutable Segments)

Cold volumes are the primary persistence mechanism. Each table is logically: **Hot Delta + Cold Immutable Segments**. Hot data lives in the MVCC B-tree (WAL-backed, mutable). Cold data lives in frozen volumes (columnar, zone maps, bloom filters, dictionary encoding, CRC-32C integrity).

### How Volumes Work

The background checkpoint thread periodically seals hot buffer rows into cold segments:

1. **Seal**: When a table accumulates enough committed rows in hot (100K for first seal, 10K incremental), the rows are written to a columnar `.vol` file in the table's directory under `volumes/`
2. **Remove from hot**: Sealed rows are removed from the B-tree and hot indexes
3. **Register segment**: The new cold segment is registered in the segment manager
4. **Persist manifest**: The manifest (volume list, tombstones, checkpoint LSN) is written to disk

Steps 2 and 3 wait for the statements writing to the table. A table still written after 2 seconds is not sealed in that cycle: its rows stay hot, kept by the WAL, until a later checkpoint. A COPY that writes its rows into volumes does the same. When the table is still written after 2 seconds, it loads its rows through the table instead. A table under constant long writes may therefore stay hot for several cycles.

On clean shutdown, a force checkpoint seals ALL remaining hot rows regardless of threshold. A session that wrote nothing since the last checkpoint, or since an open whose log held only the catalog, skips it: once the commits in flight have finished, no hot row, no WAL record, no moved AUTO_INCREMENT counter and no manifest is pending, so the close leaves every file as it is.

When snapshot isolation transactions are active, seal uses a cutoff filter: only rows of commits that every open snapshot sees are sealed. Rows of other commits stay in the hot buffer where MVCC visibility handles them correctly. This allows seal and compaction to proceed during long-running snapshot transactions instead of being blocked entirely.

### Per-Volume Skip Sets (Deduplication)

For any row_id, the newest source wins:

1. Hot buffer rows override all cold volumes
2. Newer cold volumes override older cold volumes
3. Tombstones (manifest-tracked) mark cold rows deleted by DML

During scans, a cumulative skip set is built:
1. Start with hot row_ids + committed tombstones
2. For each volume (newest first): scanner gets the skip set, then the volume's row_ids are added for older volumes
3. Results are merged with a chain scanner

No separate deduplication step is needed.

### Tombstones

When a cold row is deleted or updated, a versioned tombstone is recorded as a `(row_id, commit_seq)` pair:

- **Per-transaction pending**: Tracked on the segment manager, applied at commit with the transaction's commit sequence
- **Committed tombstones**: Stored in the manifest (version 9, with a CRC-32C; versions 6 to 8 still read), persisted atomically
- **Snapshot isolation**: A snapshot transaction sees a tombstone only when its commit was complete as the snapshot began, the same commits whose hot rows it sees. Other tombstones are invisible, so the original cold row remains visible to the older snapshot. Auto-commit transactions see all tombstones.
- **Cleared after compaction**: Rows are physically removed from the merged volume
- **Cleared after seal**: When sealed row_ids overlap with existing tombstones, those tombstones are removed (the new volume is authoritative)

### Compaction

Compaction keeps volumes at a bounded target size (`target_volume_rows`, default 1M rows).
Only volumes that need work are rewritten. At-target volumes with no tombstones are frozen and never touched.

Three categories trigger compaction:
- **Sub-target**: Volumes smaller than `target_volume_rows` (from recent seals). Merged together when count exceeds `compact_threshold`.
- **Oversized**: Volumes larger than 150% of target (legacy or bulk-loaded). Split into target-sized volumes.
- **Dirty**: At-target volumes with tombstoned rows (DELETEd or UPDATEd). Rewritten to physically remove dead rows and merge in newer versions.

The compaction process:
1. Select volumes by category (sub-target + oversized + dirty). Leave clean at-target volumes untouched.
2. Iterate selected volumes newest-first, collecting live rows (dedup by row_id, newest wins)
3. Split output into row-group aligned volumes (rounded down to nearest multiple of 64K rows from `target_volume_rows`)
4. Write each output volume to disk
5. Atomically register all new volumes and remove old ones (no visibility gap)
6. Clear tombstones for row_ids in the merged volumes
7. Persist manifest before deleting old volume files (crash safety)
8. Cutoff-filtered during snapshot isolation: only rows of commits every open snapshot sees are compacted. Tombstones of other commits are preserved. Volume seal_seq metadata tracks when each volume was created for compaction eligibility

### What Volumes Optimize

Frozen volumes store data column by column with multiple query acceleration techniques:

- **Startup**: Loading cold data from volumes takes milliseconds instead of seconds
- **Aggregation without WHERE**: `SELECT SUM(x), MIN(x), MAX(x), AVG(x), COUNT(*)` answers from pre-computed per-volume statistics without scanning any row data
- **Filtered aggregation (columnar pushdown)**: `SELECT SUM(x) FROM t WHERE col > 10` evaluates predicates and accumulates aggregates directly on raw i64/f64 arrays. Zero Value or Row object construction. Dictionary-encoded text equality predicates resolve to u32 dict_id comparisons
- **Grouped aggregation**: `SELECT exchange, COUNT(*) FROM t GROUP BY exchange` uses dictionary-indexed accumulator arrays for text columns (zero hashing in the inner loop) and FxHashMap for integer/timestamp columns. A key that is an expression of one such column, such as `GROUP BY amount / 100`, `GROUP BY LENGTH(name)` or `GROUP BY EXTRACT(YEAR FROM ts)`, is computed once per distinct key in each volume, the values of all the statement's keys together, only for the rows the statement reads; a key reading a parameter reads the one each run binds; a key that reads a subquery, a function an application registered or a function whose answer changes between calls is grouped by hash, and so is a key that gives a FLOAT, or NULLs of two types, on any row, a key beside a FLOAT key column or under a `MIN` or `MAX` of a FLOAT column or of an expression, a key under a `LIMIT` that may stop before every group is read, and a statement under a computed key whose key or aggregate fails on a row, which then fails as that grouping fails
- **DISTINCT**: `SELECT DISTINCT exchange FROM t` extracts unique values from per-volume dictionary metadata without scanning rows
- **ORDER BY PK + LIMIT**: `SELECT * FROM t ORDER BY id LIMIT 10` uses a k-way merge across sorted volume row_ids and the hot buffer B-tree, stopping after the requested rows
- **IN list pruning**: `WHERE id IN (1, 2, 3)` derives min/max bounds from the IN values for zone-map pruning
- **Zone map pruning**: Per-column min/max metadata per volume and per row group (65,536 rows, fewer in a volume of wide rows). Volumes that cannot match the WHERE clause are skipped entirely
- **Zone map proofs**: An aggregate does not test a comparison on the rows of a volume whose min and max show that every row passes it. When no condition is left for a volume that hides no row, COUNT, MIN and MAX, and SUM and AVG of an INTEGER column, are answered without GROUP BY by the volume's statistics
- **Volumes written by v0.4.2 or earlier**: After a column type change these files can hold a min, max or sum that is not that of their rows. A number or text column whose bloom filter shows no zero or empty text is not affected. Until compaction rewrites the file, SUM, AVG, MIN and MAX of another column read its rows, and its min and max are those of the row groups; a volume of 65,536 rows or fewer has no row groups, so a range condition on that column does not skip it
- **Bloom filters**: Per-column bloom filters for fast equality rejection on text columns
- **Binary search**: Sorted columns (like the primary key) use binary search to narrow scan ranges within a volume
- **Parallel scanning**: When the parallel feature is enabled (default), multiple volumes are scanned concurrently using rayon. A threshold guard ensures small queries use the sequential path to avoid scheduling overhead
- **OFFSET skip**: Large OFFSET values skip row materialization for discarded rows, only constructing Row objects for rows that will be returned

### Volume File Layout

```
/path/to/database/
  volumes/
    0123456789abcdef0123456789abcdef/   # One table, named by its id
      vol_00064d50e5946141.vol    # Sealed cold segment
      vol_00064d50e5946141.sidx   # Secondary index side file of that segment
      manifest.bin                # Segment metadata (volumes, tombstones, checkpoint LSN)
```

Volume files are written in the V5 format. A 16-byte header is followed by the column blocks, laid out row group by row group, then the metadata sections (columns, row groups, dictionary, row ids, zone maps, bloom filters, statistics, and for a volume whose row ids do not ascend, as a clustered table's do not, the positions in row id order), a section table and a fixed 32-byte footer that locates the table. Every section and every block carries its own CRC-32C. Every row group of a volume but its last holds the same number of rows, a power of two. The writer decides it as the first group fills: at 1,024 rows and at each doubling up to 65,536, it measures the widest column's decoded block, and when the next doubling would take it past 8 MiB, that row count is the volume's group size; otherwise the groups hold 65,536 rows. Narrow rows keep 65,536 rows a group whatever their number of columns; a JSON column of about 3 KB a row gives 2,048. Opening a volume reads the footer, the section table and the sections, and checks each of their checksums. Two parts wait for their first use. A column's bloom filter is read from the file and checked on the first equality probe of that column; the open reads only the filters' directory, which carries a checksum of its own. A volume that a seal or a compaction has just written keeps no filter in memory either: its filters are read from its file the same way. Filters no probe has used for three eviction passes of an idle volume are let go, and read again on the next probe. A text column's dictionary entries are built on the column's first use, from text the open has already read and checked. A volume's positions in row id order are read and checked on its first lookup by row id; a reader that finds them missing or not matching sorts the row ids instead. A block is checked each time it is read from the file. A damaged footer, section table or section makes the volume's table unavailable at open. A damaged block fails the statements that read it, with an error naming the volume file, the column and the row group, and a damaged bloom filter fails the statements that probe it; neither is skipped to answer without its rows, and the table stays open for the statements that do not need them. `PRAGMA VERIFY` reads and checks every volume file whole, past the decoded row group cache, and reports each one as ok, damaged or unreadable without changing anything. Bloom filters are serialized alongside the volume data (no rebuild on load).

Each table gets a random 128-bit id when it is created, and its directory under `volumes/` is named by the id. `CREATE TABLE` makes the directory and an empty `manifest.bin` durable before it writes its log record, and the record and every checkpoint's copy of the catalog carry the id. `ALTER TABLE ... RENAME TO` changes the catalog only: the files stay where they are, and the manifest records the new name at the next checkpoint.

A table created by an earlier version has its directory named after the table. It gets an id, and its directory moves to the id's, at the first open that finds every row in the volume files and nothing but the checkpoint's copy of the catalog after them in the log, which is how a clean close leaves a database. No file is copied or rewritten apart from the manifest, and a crash during the move is finished by the next open. A database that was not closed cleanly opens with its directories as they were and moves at the open after its next clean close. Until a table has its id, `ALTER TABLE ... RENAME TO` refuses it with an error that says to close the database and open it again.

32-bit writers use optional V5 section 12 for Bloom filters with 64-bit probe positions. The payload layout is the same as in section 9, which 64-bit writers still use. Earlier V5 readers skip the new section, so they read the rows without Bloom pruning. New readers reject a file that contains both Bloom sections.

Volume files written before V5 (the V4 format, with one CRC32 over the whole file checked at open) remain readable. Compaction rewrites them as V5 in the background, one V4 volume per table in each cycle on top of its other work, so a database moves to V5 over its first cycles after the upgrade without a separate step. Manifests are written as version 9, which records the table's id; versions 6 to 8 remain readable. Earlier versions of Stoolap cannot read V5 files or version 9 manifests. Once this version has written a manifest, which its first `CREATE TABLE` or checkpoint does, an earlier version refuses to open the database with an error that names the manifest version. Copy the database directory before upgrading if you may need to go back.

### Secondary Index Side Files

A volume of a table with a single-column B-tree index on an INTEGER, TIMESTAMP or FLOAT column, or a single-column B-tree or Hash index on a TEXT column, gets a side file beside it, `vol_<id>.sidx`, written when the volume is sealed or compacted and removed with it. A volume sealed before the index existed, or whose build was refused, gets its side file from the backfill, which runs one volume per maintenance cycle and on `PRAGMA index_backfill`. The side file holds, per indexed column, the column's distinct keys in order and the row positions of each key, in pages of 32 KiB with their own checksums. It is a sorted, paged copy of the index for that one immutable volume: a reader opens its directory once and fetches pages on demand, so a lookup touches a few pages rather than the column.

A statement whose WHERE clause bounds an indexed column with one equality, or a lower and an upper bound, probes each volume's side file before the volume's data is touched: after the zone map and bloom filter pruning, and before a metadata-only volume is reloaded. The side file's directory decides first, without a page read or a reservation: no key page in the range skips the volume (`misses`), and an estimate of the candidates (the pages inside the range exactly, the boundary pages by key interpolation) above one twentieth of the volume's rows sends the volume through the scan (`cost_scans`), so an index the statement will not use costs it no page. A volume that one position page holds (8,190 rows) is scanned about as fast as its pages are read from the file, so it is probed only when the pages are cached or fit in the cache without an eviction, at their parsed size with the raw page of a read beside them (else `page_scans`): under a budget too small for its volumes' pages, a table of small volumes keeps the scan's cost rather than paying a file read per volume. Otherwise the probe reads the boundary key pages through a reader of its own, let go before the decision is handed on, and yields the exact candidate positions; an empty answer skips the volume without a reload, and an exact count above the same share sends the volume through the scan. The candidates are read window by window (4,096 positions), each row checked by the same rules as the scan (the visibility bitmap, the committed tombstones under the snapshot rule, the transaction's own deletions, the hot version that shadows a cold copy) and materialized with only the columns the statement needs, so a LIMIT stops after the window that satisfies it; the other predicates of the statement, a text equality among them, are checked on the candidates alone, without the dictionary pass over the whole volume the scan would make first. When the volume's turn comes the walk's reader takes one working reservation from `INDEX_CACHE_MB` and lets it go when the walk ends, so a budget that holds one reader serves the volumes of a statement in turn; refused, the volume goes through the scan (`refused`), and admitted, the reader completes on its own buffers whatever the cache admits afterwards. A TIMESTAMP bound outside the range nanoseconds hold (past the year 2262, before 1677) has no exact key: the column goes through the scan, where such a bound is left to the timestamp comparison itself rather than narrowed by nanoseconds. The ordered LIMIT collector, which the executor calls again with a larger offset for a residual predicate, sorts the walk's positions so its order is the scan's whatever the admission decides per call; the positions are admitted against `INDEX_CACHE_MB` beside the reader and charged while they live, and refused, the scan reads the same order. A closed scanner lets its walk's reader go, as a dropped one does. A side file whose column does not stand for the index's current identity (an older volume, or an index recreated since) goes through the scan (`ineligible`). `PRAGMA INDEX_READ_STATS` counts probes, misses, candidates, rows, windows, refusals, ineligible volumes, cost-decided scans, page-decided scans and reloads.

Side files are built under two process-wide budgets, set with `PRAGMA INDEX_CACHE_MB` (the pages readers hold, default 16) and `PRAGMA INDEX_BUILD_MB` (the workspaces of the builds in flight and the decode of their input, one row group at a time, default 64). A build that does not fit beside the others is refused and the volume is published without a side file, uncovered, with the refusal counted and logged; a side file that cannot be written or read back is counted apart. An error reading the volume itself fails the seal or the compaction, as any other error preparing the volume does. Lowering a budget never revokes what a reader or a build already holds. Each side file column records the identity of the index definition it was built for: the LSN of the WAL record that created the index, which the catalog keeps through checkpoint copies, replay and restore and never issues twice, so an index dropped and created again with the same definition is a new index. A seal or compaction compares its side files with the catalog under the DDL guard before it publishes: a side file none of whose columns still stands for a current index is discarded and the volume published uncovered; a column whose index changed meanwhile is simply never served, while the other columns of the same file stay covered. The seal holds the DDL guard through its hot cleanup, so index and column DDL wait for a seal's fence section. Side files of the earlier format (VERSION 3) carry no identities and count as uncovered. An uncovered volume is covered again when a compaction rewrites it, or before that by the backfill: one volume per maintenance cycle, or a whole pass on `PRAGMA INDEX_BACKFILL`, builds the side file beside the volume under half of `INDEX_BUILD_MB` while nothing else builds, so the seal always keeps its share, and attaches it under the DDL guard once it covers every current index and the volume is still registered; a file that does not is discarded, and a volume compacted away meanwhile takes its file with it. A reader holding an older view keeps scanning the volume; the next read probes it. A file that replaces a volume's side file carries its generation's name, `vol_<id>.g<generation>.sidx`, beside the plain one the seal wrote: no generation is overwritten in place, the holders of the file before keep reading it, reopen attaches the newest generation that opens and retires the rest, and every generation goes with its volume. A reader checks the column's identity against the catalog before its first row, so a file attached at reopen for an index that was since recreated sends the volume through the scan. `PRAGMA INDEX_STATS` reports the three ledgers (cache, builds, resident directories), their refusals, and the builds failed and side files discarded since the process started.

A table rename moves side files with their volumes; DROP TABLE, TRUNCATE and compaction retire them with their volumes, each removed once its last reader lets go. DROP INDEX takes out and removes the side file of every volume none of whose columns, at the positions the volume holds them, still stands for a current index; a file that still serves another index stays whole until the volume's next compaction builds it anew. A reopen makes the same decision once the log is replayed and the catalog is final, so a file a replayed DROP would have removed stays when a later CREATE stands for it. On reopen a side file is attached to its volume when it reads correctly; one that does not open is left in place and logged, and its volume is uncovered until the next compaction rewrites it.

### Checkpoint Cycle

`PRAGMA CHECKPOINT` (and the periodic background cycle) executes:

1. **Take the boundary**: Write copies of the DDL entries into a new WAL file and sync it. The LSN before them is the boundary, and the last commit sequence given by then says which commits are older. A crash before every manifest is durable replays the copies after the records below the boundary, and a table copy finding its table already replayed leaves it, with its rows, as it is
2. **Seal**: Move hot buffer rows into new immutable `.vol` files (per-table seal fence ensures DML consistency)
3. **Ask for the cut**: The WAL may go up to the boundary once every older commit has finished and none of its rows is only in the hot buffer. No writer waits for this. If the answer is no, the boundary is kept and later cycles try it again without writing new copies; `PRAGMA CHECKPOINT` always takes a new one
4. **Persist manifests**: Write `manifest.bin` per table (volume list, tombstones, checkpoint LSN) atomically via fsync-before-rename. In every sync mode the WAL is synced first through every commit the manifest names, so a power loss leaves a row with its old or its new value
5. **WAL truncate**: Remove WAL entries before the boundary (only when step 3 allowed it and all manifests are persisted)
6. **Compact**: Merge sub-target, oversized, and tombstoned volumes into target-sized outputs. Runs inline for explicit `PRAGMA CHECKPOINT`, offloaded to a background thread for the periodic automatic cycle.

### Constraints and DML

Volume-backed tables enforce all constraints:

- **Primary key**: Checked against cold segments using zone maps and binary search
- **Unique indexes**: Checked against cold segments with zone map pruning, bloom filters, and per-volume hash indexes (built lazily on first lookup per column set, never invalidated since volumes are immutable)
- **UPDATE and DELETE**: A tombstone is created for the cold row (deferred to commit). The new version goes to hot. The skip set handles dedup during scans
- **TRUNCATE and DROP TABLE**: Cold segments and tombstones are cleared both in memory and on disk

### Schema Changes

ALTER TABLE operations work on tables with frozen volumes. When the schema changes (ADD COLUMN, DROP COLUMN, etc.), volume data is normalized on read:

- **ADD COLUMN**: New column returns NULL or the column's DEFAULT value for volume rows. When rows are sealed or compacted, the default is materialized
- **DROP COLUMN**: Dropped column is skipped during projection
- **RENAME COLUMN**: Column matching is by name, so the renamed column maps correctly
- **MODIFY COLUMN**: A change of type rewrites, with the table closed, every volume holding the column in the old type, the hot rows and the indexes over the column, and validates NOT NULL and UNIQUE first. A database left with volumes in an older type is repaired the same way when it opens

For the other changes no volume rebuild is needed. The next seal or compact cycle produces new segments with the updated schema.

### Memory Model

| Mode | Hot buffer | Cold segments |
|------|-----------|---------------|
| `memory://` | All data in arena | None (no persistence) |
| `file://` (small tables) | All data in arena | None (below seal threshold) |
| `file://` (large tables) | Recent rows only | Sealed historical data in columnar volumes |

For large tables, the hot buffer contains only rows added or modified since the last seal. Historical data stays in cold segments and is merged during scans.

## Backup Snapshots

### How Snapshots Work

`PRAGMA SNAPSHOT` creates a full backup of all tables to `.bin` files. This is separate from the checkpoint cycle and is intended for manual backup and disaster recovery.

Snapshots capture:
1. All table schemas
2. All committed data (both hot buffer and cold volume rows)
3. Point-in-time consistency via commit sequence cutoff
4. Index and view definitions in per-timestamp `ddl-{timestamp}.bin` files (BTree, Hash, Bitmap, HNSW indexes and all views)

The DDL file is critical for timestamped restore: snapshot `.bin` files contain only row data and schema, not index or view definitions. Timestamped restore requires the matching `ddl-{timestamp}.bin` and fails if it is missing. Non-timestamped restore uses current in-memory definitions as a fallback.

### Snapshot Configuration

```sql
-- Number of backup snapshots to retain per table (default: 3)
PRAGMA keep_snapshots = 3;

-- Manually create a backup snapshot
PRAGMA SNAPSHOT;

-- Restore from latest backup snapshot
PRAGMA RESTORE;

-- Restore from a specific backup
PRAGMA RESTORE = '20260315-100000.000';
```

Backup and restore are also available from the CLI:

```bash
# Create backup
stoolap -d "file:///path/to/db" --snapshot

# Restore (requires database to open successfully)
stoolap -d "file:///path/to/db" --restore

# Restore when volumes/manifests are corrupted (cleans up first)
stoolap -d "file:///path/to/db" --reset-volumes --restore
```

A backup is read only by a restore. An open recovers from the volumes and the WAL alone, even when no table has a manifest left, for example after the last table was dropped. `--reset-volumes` without `--restore` therefore opens an empty database and leaves the backups in `snapshots/` for a later `--restore`. When no backup is complete (a table file or its `ddl-*.bin` is missing), `--restore` restores each table the newest backup lists from that table's newest file.

### Snapshot Files

Snapshots are stored as binary files, organized per table:
```
/path/to/database/
  snapshots/
    snapshot_meta.bin               # Global snapshot metadata
    ddl-20240101-120000.000.bin    # Index/view definitions for this timestamp
    manifest-20240101-120000.000.json  # Table list for this snapshot batch
    table_name/
      snapshot-20240101-120000.000.bin
    other_table/
      snapshot-20240101-120000.000.bin
```

Each table has its own subdirectory. Filenames include the timestamp of creation. Old snapshots beyond `keep_snapshots` are automatically cleaned up.

### Lock File

The database lock file (`db.lock`) uses OS-level file locking (flock) to prevent concurrent access. The lock file is **not** deleted on shutdown because flock protects the inode, not the pathname. Deleting the file while the lock is held would allow a race where another process creates a new inode and acquires its own lock. The stale file on disk is harmless and is re-locked on the next open.

## Recovery Process

When opening a database, Stoolap performs recovery automatically:

1. **Load Manifests + Volumes**: For each table directory under `volumes/`, load manifest.bin and its cold volumes; the replay of the `CREATE TABLE` record that carries a directory's id gives it to its table
2. **Migrate Legacy Snapshots** (v0.3.7 only): If no table has a manifest and `snapshots/` holds table snapshots but no backup files (`ddl-*.bin`, `manifest-*.json`), automatic migration runs (see below)
3. **Replay WAL**: Apply operations logged after the checkpoint LSN
   - INSERT with row_id already in a volume: skip (idempotent)
   - INSERT with tombstoned row_id: apply to hot (post-seal UPDATE)
   - UPDATE/DELETE: apply to hot buffer (creates shadow)
   - Only committed transactions are applied
4. **Rebuild Indexes**: Populate hot indexes from recovered data
5. **Sync Auto-increment**: Ensure counters account for cold segment max row IDs
6. **Post-recovery Checkpoint**: If WAL replay left rows in the hot buffer, a checkpoint runs before the database accepts queries, as it does at close. It seals them to cold volumes, which keeps queries from scanning a large hot buffer, persists the manifests, moves the recovery boundary past the replayed log and truncates the WAL below it. The next open, after another crash, replays only what was written since, instead of sealing the same log into another volume. The boundary does not move while a table is unavailable or a column type change is incomplete; a checkpoint that fails fails the open.
7. **Ready for Operations**: Database is now available

Recovery is transparent to the application.

### Migration from v0.3.7

Databases created with Stoolap v0.3.7 or earlier used a different persistence format based on snapshot `.bin` files. When opening such a database for the first time with a newer version:

1. The engine finds no manifest and a `snapshots/` directory without the files a backup writes
2. All legacy snapshot data is loaded into the hot buffer
3. The data is immediately sealed into immutable cold volumes in `volumes/<table>/`
4. The old `snapshots/` directory and `snapshot_meta.bin` are removed
5. On subsequent opens, only the volume-based format is used, and the open after a clean close moves each table's directory to one named by its id

Migration is automatic and one-time. You will see `[migration]` messages on stderr during this process. No user intervention is required.

### Tables renamed by v0.4.0 or v0.4.1

v0.4.0 and v0.4.1 recorded `ALTER TABLE ... RENAME COLUMN` without its place among the table's other column changes. Which volume column a name stands for is then not always known, and a release up to 0.5.1 could read a column's DEFAULT, or another column's values, for rows in a volume sealed before a later rename, drop or add; a compaction wrote that reading into the volume.

The first open by a later release writes each volume of such a table again, once, under the names it is read by at that open, and clears the unordered history. From then on every column change of the table is kept in order, a rename keeps the column's values, and `ALTER TABLE ... MODIFY COLUMN` is accepted for it. The open takes time and disk space in proportion to the table's volumes, and the old volume files are removed when it is done. Nothing is rewritten at later opens.

What to know before upgrading:

- **The table keeps what it reads, right or wrong.** A row that already reads a DEFAULT in place of its own value keeps the DEFAULT. Before the open, the row's own value may still be in the old volume file; after it, it is not. A copy of the database directory taken before the upgrade is what keeps it.
- **Indexes are not changed.** An index made before a rename by those releases is still listed under the column's old name and is not used for the new one, as before the upgrade. Drop it and create it again to use it.

If the volumes cannot be written again (a full disk, for example) and every old one read whole, the table is opened read-only for that session: it is read as before, every statement that would change it fails with the error kind `table_read_only`, `PRAGMA RESTORE` is refused, and the other tables work. The next open tries again. If an old volume is missing or does not read, or the new manifest may or may not have been written, the table is unavailable for that session: no statement reads, writes or drops it, no file of it is removed, `PRAGMA VERIFY` reports none of its volumes `ok`, and the next open goes by the manifest that is on disk.

### A DEFAULT kept as text

Up to v0.4.2 an `ALTER TABLE ... ADD COLUMN` left in the WAL, every snapshot written before v0.3.7, and a v0.3.7 close kept a column's DEFAULT as its text, without the value the rows from before the column read. Those releases read the text back only when it was a plain literal; for an expression such as `2 + 3`, `UPPER('a')` or `CAST('2200-01-01' AS TIMESTAMP)` their rows read NULL after a reopen.

A later release gives those rows the value `ADD COLUMN` computes from the text today, which is the value they read in the session that added the column: `5`, `'A'`, `2200-01-01`. The value is computed once at the open and kept by the next checkpoint. A plain literal is read as before.

Two cases keep NULL:

- **A DEFAULT whose value depends on when it is computed**, such as `NOW()`, `CURRENT_TIMESTAMP` or `RANDOM()`. Its value at the add is not known, and the time of the open would be another value. A row written afterwards still takes the DEFAULT as it is written.
- **A row the older release already wrote with NULL.** Once such a database was opened by that release and checkpointed or closed, the release wrote NULL into the rows themselves, and that is the value they keep. `UPDATE t SET c = <value> WHERE c IS NULL` gives them a value.

### Crash Safety

| Scenario | Recovery | Data loss? |
|----------|----------|------------|
| Crash during DML | WAL replay | None |
| Crash during checkpoint (before manifest) | Old manifest, WAL replays all | None |
| Crash during manifest write | Atomic rename: old or new | None |
| Crash after manifest, before WAL truncation | Volumes + redundant WAL, idempotent replay | None |
| Crash during compaction (before manifest) | Old volumes intact | None |
| Crash after compaction manifest | New volume, old files orphaned, cleaned up | None |

One atomic state transition: the manifest write. Everything before is preparation (discardable). Everything after is cleanup (repeatable).

### Recovery Example

```rust
// Opening automatically triggers recovery if needed
let db = Database::open("file:///path/to/database")?;

// Database is ready with all committed data restored
let results = db.query("SELECT * FROM users", ())?;
```

## Configuration Options

### Connection String Parameters

```
file:///path/to/database?sync_mode=2&checkpoint_interval=60&compact_threshold=4&keep_snapshots=3
```

| Parameter | Description | Default | Runtime |
|-----------|-------------|---------|---------|
| sync_mode | WAL sync mode: none, normal, full (or 0, 1, 2) | normal | DSN only |
| sync_interval_ms | Minimum ms between syncs in normal mode | 1000 | DSN only |
| wal_flush_trigger | Buffer size in bytes before WAL flush | 32768 | DSN only |
| wal_buffer_size | WAL write buffer size in bytes | 65536 | DSN only |
| checkpoint_interval | Seconds between checkpoints (0 = disabled) | 60 | PRAGMA |
| compact_threshold | Sub-target volumes per table before merging | 4 | PRAGMA |
| target_volume_rows | Target rows per cold volume (min 65536) | 1048576 | PRAGMA |
| keep_snapshots | Backup snapshots to retain per table | 3 | PRAGMA |
| hot_max_rows | Committed hot rows per table that request an early seal (0 = off) | 262144 | PRAGMA |
| hot_max_bytes | Hot row bytes per table above which commits wait for a seal (0 = off) | 0 | PRAGMA |
| index_cache_mb | Budget of the secondary index pages readers hold, in MB | 16 | PRAGMA |
| index_build_mb | Budget of the secondary index builds in flight, in MB | 64 | PRAGMA |
| checkpoint_on_close | Seal all hot rows on clean shutdown | on | DSN only |

Legacy parameter names are accepted for backward compatibility:
- `snapshot_interval` maps to `checkpoint_interval`
- `snapshot_compression` maps to `compression`

### PRAGMA Commands

```sql
-- Read current settings
PRAGMA sync_mode;
PRAGMA checkpoint_interval;
PRAGMA compact_threshold;
PRAGMA keep_snapshots;
PRAGMA wal_flush_trigger;

-- Modify settings
PRAGMA sync_mode = 2;
PRAGMA checkpoint_interval = 60;
PRAGMA compact_threshold = 4;
PRAGMA keep_snapshots = 5;
PRAGMA wal_flush_trigger = 10000;

-- Create a backup snapshot
PRAGMA snapshot;

-- Run checkpoint cycle manually
PRAGMA checkpoint;
```

## Best Practices

### Durability vs Performance

Choose sync_mode based on your requirements:

| Use Case | Recommended sync_mode | Write Throughput |
|----------|----------------------|-----------------|
| Development/Testing | 0 (None) | Highest. No fsync overhead. Data durable at checkpoint. |
| General Use (recommended) | 1 (Normal) | High. Fsync at most once per second. ~1s durability gap. |
| Financial/Critical Data | 2 (Full) | Lower. Fsync per WAL write. Zero data loss on crash. |

### Checkpoint Frequency

- **Frequent checkpoints** (low interval): Faster recovery, more disk I/O
- **Infrequent checkpoints** (high interval): Slower recovery, less disk I/O

For databases with high write rates, consider shorter intervals.

### Disk Space

Monitor disk usage:
- WAL files grow until the next checkpoint
- Old volumes are compacted when threshold is exceeded
- Old backup snapshots are retained based on `keep_snapshots`

### Backup Strategy

For backups:
1. Create a manual snapshot: `PRAGMA snapshot;`
2. Copy the entire database directory while the database is idle
3. For hot backups, use filesystem snapshots (ZFS, LVM)

## Directory Structure

A persistent database creates this directory structure:

```
/path/to/database/
  db.lock                              # Lock file for single-writer
  wal/
    wal_NNNNNN.log                     # WAL segment files
    checkpoint.meta                    # WAL truncation metadata
  volumes/
    <table id>/
      vol_XXXXXXXXXXXXXXXX.vol         # Sealed cold segment
      manifest.bin                     # Segment metadata (volumes, tombstones, checkpoint LSN)
  snapshots/                           # Created by PRAGMA SNAPSHOT (backup)
    snapshot_meta.bin                   # Global snapshot metadata
    ddl-TIMESTAMP.bin                  # Index/view definitions per snapshot batch
    manifest-TIMESTAMP.json            # Table list per snapshot batch
    table_name/
      snapshot-TIMESTAMP.bin           # Per-table backup snapshot files
```

## Error Handling

### Corrupt WAL

If WAL corruption is detected during recovery:
- Stoolap attempts to recover up to the last valid entry
- Corrupted entries at the end are discarded
- A warning is logged

### Missing or Damaged Volume

A volume that the manifest lists holds rows that exist nowhere else once the WAL below the checkpoint is truncated. If, after the WAL is replayed, a listed volume file is missing, does not read (a failed checksum, a truncated file) or is not the file the manifest recorded for it (the manifest keeps each V5 file's length, random nonce and section table checksum, so a file swapped in from another volume or another database is caught), the database still opens, but that table is unavailable: every statement on it, read or write, fails with an error that names the table, the segments that did not load and the reason, instead of answering without their rows. The other tables are not affected. While a table is unavailable, checkpoints do not move the recovery boundary, so the WAL keeps every record since the last good checkpoint (a `DELETE` of a row only the missing volume holds is recorded nowhere else) and grows until the table is repaired; the seal leaves its rows in the hot buffer, and compaction and the column type repair leave its volumes alone, since a rewrite that cannot see every copy of a row could drop a tombstone that still hides one, and `PRAGMA SNAPSHOT` fails instead of publishing a backup without its rows, so the last good backup is kept. Putting the file back and reopening makes the table available again; `DROP TABLE` removes it; otherwise restore from a backup snapshot:

```bash
stoolap -d "file:///path/to/db" --reset-volumes --restore
```

Two cases differ. A table in which v0.4.0 or v0.4.1 renamed a column, and whose volumes were not yet written again, is not removed by `DROP TABLE` while a volume of it is missing or does not read: its files are kept as they are (see [Tables renamed by v0.4.0 or v0.4.1](#tables-renamed-by-v040-or-v041)). And a volume written up to 0.5.1 whose TIMESTAMP block does not read when the open checks its times leaves that table unavailable in the same way, instead of failing the open.

### Missing Manifest

A table created with an id has a `manifest.bin` from its creation on. If, after the WAL is replayed, a table the catalog holds has no manifest in its directory, or no directory, its sealed rows are gone, and the open fails with an error that names the table and the path instead of opening the table empty. The volume files left in the directory are kept. Recover with `--reset-volumes --restore` from a snapshot as above.

### Disk Full

If disk becomes full:
- WAL writes will fail
- Transactions will be rolled back
- Free disk space before continuing

### Lock Contention

Only one process can open a database directory:
- A lock file (`db.lock`) prevents concurrent access
- If a previous process crashed, the lock is automatically released on open

## Example: Complete Configuration

```rust
use stoolap::Database;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Open with custom persistence settings
    let db = Database::open(
        "file:///var/lib/myapp/data?sync_mode=2&checkpoint_interval=120&keep_snapshots=5"
    )?;

    // Fine-tune at runtime
    db.execute("PRAGMA wal_flush_trigger = 5000", ())?;
    db.execute("PRAGMA compact_threshold = 8", ())?;

    // Your application logic...
    db.execute("CREATE TABLE events (id INTEGER PRIMARY KEY AUTO_INCREMENT, data JSON)", ())?;

    // Force a backup snapshot before maintenance
    db.execute("PRAGMA snapshot", ())?;

    Ok(())
}
```
