---
layout: doc
title: Known Limitations
category: Development
order: 2
---

# Known Limitations

This page consolidates all known limitations across Stoolap. Each limitation is categorized by feature area and links to the relevant documentation for more details.

## JSON

- **No path query functions**: JSON_CONTAINS and JSON_CONTAINS_PATH are not yet available.
- **No JSON property indexing**: Indexes cannot be created on values within JSON documents.

See [JSON Support]({{ '/docs/data-types/json-support/' | relative_url }}) for supported JSON features.

## Foreign Keys

- **Single-column only**: Composite foreign keys (referencing multiple columns) are not yet supported.
- **Self-referencing insertion order**: Self-referencing foreign keys require careful ordering of inserts.

See [Foreign Keys]({{ '/docs/sql-features/foreign-keys/' | relative_url }}) for full FK documentation.

## Date and Time

- **UTC only**: Timestamps are normalized to UTC internally. There are no explicit functions for time zone conversion.

See [Date and Time Handling]({{ '/docs/data-types/date-and-time/' | relative_url }}) for supported date/time features.

## Temporal Queries (AS OF)

- **Tables only**: AS OF names a table; on a view or a CTE it is an error, and a view's query cannot read a table AS OF.
- **System clock dependency**: Timestamp resolution depends on the system clock precision.
- **A bounded history window**: History starts at the last open and ends where a table's version limit, the 24-hour background cleanup, a checkpoint, a compaction, a TRUNCATE, a column change, a VACUUM or the 262,144-commit log cut it. A point outside it is an error naming the oldest point still readable, never a partial answer.

See [Temporal Queries]({{ '/docs/sql-features/temporal-queries/' | relative_url }}) for AS OF usage.

## Views

- **Read-only**: INSERT, UPDATE, and DELETE on views are not supported.
- **Shared namespace**: View names and table names share the same namespace and cannot conflict.
- **Nesting limit**: Maximum nesting depth of 32 levels (16 in a debug build) prevents infinite recursion from circular definitions.

See [Views]({{ '/docs/sql-features/views/' | relative_url }}) for view documentation.

## ALTER TABLE

- **Blocking**: ALTER TABLE operations may temporarily block concurrent writes.
- **No composite PK changes**: Composite primary key modifications are not supported.

See [ALTER TABLE]({{ '/docs/sql-features/alter-table/' | relative_url }}) for full syntax.

## Upsert (ON CONFLICT / ON DUPLICATE KEY)

- **No MySQL VALUES() syntax**: Stoolap uses `EXCLUDED.column` (PostgreSQL-style) instead of MySQL's `VALUES(column)` to reference incoming insert values.

See [Upsert]({{ '/docs/sql-features/on-duplicate-key-update/' | relative_url }}) for full upsert documentation.

## WebAssembly (WASM)

| Feature | Status |
|---------|--------|
| File persistence | Not available (in-memory only, data lost on page reload) |
| Background threads | Not available (no parallel execution, no automatic cleanup) |
| Cleanup | Manual only (use `VACUUM` or `PRAGMA vacuum`) |
| WAL / Snapshots | Not available (no crash recovery needed) |

See [WebAssembly]({{ '/docs/drivers/wasm/' | relative_url }}) for WASM usage.

## Cold Segments (Frozen Volumes)

- **AS OF on cold rows**: Cold rows keep no version history, so an AS OF query reads a table with cold segments only at points after its newest checkpoint moved rows into them.
- **Compaction memory**: Compaction materializes the full cold dataset in memory before rewriting. For tables with millions of cold rows, this causes a temporary memory spike. Similarly, parallel GROUP BY on 4+ volumes materializes one group map per volume simultaneously before merging.
- **Skip-set cloning**: Each scan builds per-volume skip sets by cloning cumulative row_id sets. For tables with many volumes, this is O(N*V). Compaction keeps volume counts low (default threshold: 4).
- **WAL growth between checkpoints**: The background thread aims to cut the WAL every `checkpoint_interval`, also while writers never pause. It looks once per interval, so the first cut after a manual checkpoint can take almost two intervals, and a cut that is held back (see the next item) comes later. Until then the WAL holds every write since the last boundary. There is no limit by size: a high write rate with a long interval makes a large WAL and a longer recovery. With `checkpoint_interval=0` the background thread cuts it only when a seal it was asked for leaves no row hot.
- **A long reader holds the WAL**: A row committed before the checkpoint's boundary that an open snapshot transaction does not see stays in the hot buffer, and the WAL is not cut past it until that transaction ends. Transactions that begin after the boundary do not hold it. A COPY loading rows into volumes, and an open transaction that created a table, hold it the same way until they end.
- **Snapshot transactions limit seal throughput**: Active snapshot isolation transactions use cutoff-filtered seal: only rows of commits every open snapshot sees are sealed. Rows of other commits remain in the hot buffer. Under long-running snapshots with high write throughput, the hot buffer grows proportionally to the writes since the snapshot started. Compaction similarly filters: only volumes and tombstones of commits every open snapshot sees are physically applied.

- **Window functions + LIMIT on large tables**: Window functions materialize all rows before LIMIT is applied. `ROW_NUMBER() OVER (...) LIMIT 10` on a large table processes every row. Workaround: use PARTITION BY to enable the streaming window path.

See [Persistence]({{ '/docs/architecture/persistence/' | relative_url }}) for full details.

## Cold Segments (Accepted Tradeoffs)

These are deliberate design decisions, not bugs:

- **Binary search only for Integer/Timestamp columns**: Float, Text, and Boolean columns in cold segments fall back to linear scan with zone map pruning. Binary search is only available on sorted i64-based columns.
- **ALTER TABLE only modifies hot schema**: Cold volumes retain their original schema. Column additions, drops, and renames are normalized at scan time. DROP COLUMN does not reclaim cold storage space until the next compaction cycle.

## Transactions

- **Functions that write inside a WHERE**: a scalar function registered through the API that writes to its own transaction while an UPDATE's WHERE runs can make the statement wait forever, and if it writes the row it is asked about and then fails, the UPDATE may finish without its error.

## General SQL

- **No stored procedures or triggers**: Only built-in functions and SQL statements are supported.
- **No user-defined functions**: Custom functions cannot be registered through SQL.
- **No GRANT/REVOKE**: There is no access control or permission system. Stoolap is an embedded database, so access control is managed at the application level.
- **No full-text search**: Only pattern matching (LIKE, ILIKE, GLOB, REGEXP) is available.
- **No materialized views**: Views are always computed on demand.
- **No event-based notifications**: There is no LISTEN/NOTIFY mechanism.

## Data Types

- **No BLOB/BINARY type**: Binary data is not directly supported as a column type.
- **No ARRAY type**: Array columns are not supported. Use JSON arrays as an alternative.
- **No ENUM type**: Enumerated types are not available. Use TEXT with CHECK constraints as an alternative.
- **No INTERVAL type as column**: INTERVAL is supported in expressions (e.g., `NOW() - INTERVAL '1 day'`) but not as a stored column type.
