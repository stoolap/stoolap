---
layout: doc
title: Transaction Isolation
category: Architecture
order: 5
---

# Transaction Isolation in Stoolap

Stoolap implements Multi-Version Concurrency Control (MVCC) to provide transaction isolation with minimal locking overhead. This document explains how transactions work in Stoolap and the available isolation levels.

## Implemented Isolation Levels

Stoolap currently supports two isolation levels:

1. **READ COMMITTED** - The default isolation level where a transaction only sees data that has been committed by other transactions. Each query within the transaction may see different versions of data as other transactions commit.

2. **SNAPSHOT** (also known as REPEATABLE READ) - Provides a consistent view of the database as it was when the transaction started. All queries within the transaction see the same snapshot of data, regardless of concurrent commits by other transactions.

### Isolation Level Aliases

The following SQL-standard isolation level names are accepted as aliases:

| Alias | Maps To |
|-------|---------|
| `REPEATABLE READ` | `SNAPSHOT` |
| `SERIALIZABLE` | `SNAPSHOT` |
| `READ UNCOMMITTED` | `READ COMMITTED` |

## Setting Isolation Levels

Stoolap provides multiple ways to control transaction isolation levels:

### Connection-level Default Isolation Level

Set the default isolation level for the current connection using `SET isolation_level`:

```sql
-- Set connection default to READ COMMITTED (default)
SET isolation_level = 'READ COMMITTED';

-- Set connection default to SNAPSHOT
SET isolation_level = 'SNAPSHOT';
```

Both `isolation_level` and `transaction_isolation` are accepted as variable names. `SET` with any other name is an error that names it, such as `unknown SET: isolationlevel. Known: isolation_level, transaction_isolation`.

This setting affects:
- **Auto-commit transactions** - Queries executed without an explicit transaction
- **Transactions started with BEGIN** - When no isolation level is specified
- **Transactions started with `db.begin()`** in the Rust API

The setting belongs to the connection (one `Database` handle). Another handle on the same database, including one from `db.clone()` or from opening the same DSN again, keeps its own level. `db.set_default_isolation_level(...)` sets the same value as `SET isolation_level`. A connection that never sets a level runs at READ COMMITTED.

Inside an open transaction, `SET isolation_level` changes that transaction's level instead. A READ COMMITTED transaction set to SNAPSHOT reads, from then on, the commits that were complete at that `SET`; a transaction that already reads a snapshot keeps it.

### Transaction-specific Isolation Level

Override the connection's default isolation level for a specific transaction:

```sql
-- Start a transaction with READ COMMITTED isolation level
BEGIN TRANSACTION ISOLATION LEVEL READ COMMITTED;

-- Start a transaction with SNAPSHOT isolation level  
BEGIN TRANSACTION ISOLATION LEVEL SNAPSHOT;
```

### Programmatic Transaction Control (Rust API)

When using the Stoolap library programmatically:

```rust
use stoolap::api::Database;
use stoolap::IsolationLevel;

// Use connection default
let tx = db.begin()?;

// Explicitly specify isolation level
let tx = db.begin_with_isolation(IsolationLevel::SnapshotIsolation)?;

// Set default isolation level for all future transactions
db.set_default_isolation_level(IsolationLevel::SnapshotIsolation)?;
```

**Important**: Transaction-specific isolation levels always take precedence over the connection default.

## MVCC Implementation

Stoolap's MVCC implementation uses a combination of techniques to provide efficient transaction isolation:

### Transaction IDs and Timestamps

- Each transaction is assigned a unique transaction ID (`txnID`)
- Begin timestamps are assigned when the transaction starts
- Commit timestamps are assigned when the transaction commits
- Timestamps are used to determine data visibility between transactions

### Row Versioning

- Each row maintains a full version chain linked via `prev` pointers
- Each version includes:
  - Creation transaction ID
  - Deletion transaction ID (if applicable)
  - Column values at that version
  - Pointer to previous version
- Version chains enable concurrent transactions to see different historical versions
- New versions are always created (immutability) - existing versions never modified

### Visibility Rules

The core visibility rules in Stoolap determine which row versions are visible to a transaction:

#### READ COMMITTED Mode

In READ COMMITTED mode (the default):
- A transaction sees its own uncommitted changes
- A transaction sees all changes committed by other transactions at the time of each query
- A transaction never sees uncommitted changes from other transactions

When the storage layer evaluates a `DELETE` filter itself, scanning hot rows or reading them through a secondary index, it checks that each matching hot row still has the writer seen by the filter and that the deleting transaction holds the write claim. If another transaction changed the row after it was read, the statement returns `write_conflict` instead of deleting the newer version. The changed row is left as the other transaction wrote it, and the statement's other deletions are rolled back with the statement. Changes committed before the row is read are eligible for normal predicate evaluation.

This check does not cover `DELETE ... RETURNING` or a `DELETE` whose filter the executor evaluates in memory. These read the changed row again, evaluate the filter on the new version and delete it if it still matches.

#### SNAPSHOT Mode

In SNAPSHOT mode:
- A transaction sees its own uncommitted changes
- A transaction sees exactly the changes of the commits that were complete when it started
- A commit still in progress when the transaction started stays invisible for the whole transaction, even after it completes; so do commits made after it started

## Transaction Operations

### Beginning a Transaction

A transaction can be started with various forms of the `BEGIN` statement:

```sql
-- Start a transaction with default isolation level (READ COMMITTED)
BEGIN;

-- Alternative syntax
BEGIN TRANSACTION;

-- Start with specific isolation level
BEGIN TRANSACTION ISOLATION LEVEL READ COMMITTED;
BEGIN TRANSACTION ISOLATION LEVEL SNAPSHOT;
```

Transactions can also start implicitly with the first statement execution if no explicit transaction is active.

### Performing Operations

Within a transaction, you can perform the following operations:

- **SELECT** - Reads data visible to the transaction
- **INSERT** - Creates new row versions
- **UPDATE** - Creates new row versions and marks old versions as deleted
- **DELETE** - Marks row versions as deleted

### Committing a Transaction

Transactions are committed with the `COMMIT` statement:

```sql
COMMIT;
```

During commit:
1. A commit timestamp is assigned to the transaction
2. All changes become visible to other transactions (based on their isolation level)
3. The transaction is removed from the active transactions list
4. If a transaction-specific isolation level was set, it reverts to the session default

### Rolling Back a Transaction

Transactions can be rolled back with the `ROLLBACK` statement:

```sql
ROLLBACK;
```

During rollback:
1. All changes made by the transaction are discarded
2. The transaction is removed from the active transactions list
3. If a transaction-specific isolation level was set, it reverts to the session default

Through the storage API, `Table::rollback` and `Table::close` undo nothing. The table's changes, the rows it claimed and a sealed table's pending deletions stay with its transaction, and its commit still writes them. Until the transaction commits or rolls back, another transaction's write of those rows fails with `write_conflict`. To undo the changes, roll back the transaction.

## Concurrency Control

Stoolap uses optimistic concurrency control with lock-free design:

1. Transactions proceed without acquiring any locks
2. Multiple writers can work concurrently on different rows
3. A write that meets another transaction's uncommitted change to the same row fails at once; it does not wait
4. At commit time, a SNAPSHOT transaction checks for write-write conflicts

Both fail with `Error::WriteConflict`, whose kind is `write_conflict` and for which `Error::is_retryable()` is true. The error names the table, and the row and the transaction holding it where they are known. A refused statement keeps nothing and leaves its transaction open. A refused COMMIT rolls the transaction back: begin a new one and run its reads and writes again, since a second COMMIT finds no transaction and writes nothing. See [Error Handling](../getting-started/api-reference#error-handling).

### Write-Write Conflict Detection

For SNAPSHOT isolation, Stoolap implements write-write conflict detection to prevent lost updates:

- When a transaction begins, it records a begin timestamp
- When rows are modified, write timestamps are tracked
- At commit time, if any row being written has a write timestamp greater than the transaction's begin timestamp, a conflict is detected
- The commit fails with `write conflict: row 1 of table 'accounts' was modified by another transaction`
- An UPDATE or DELETE matches the rows its WHERE finds as the snapshot sees them, whichever column it names, the primary key included. A row another transaction deleted after the snapshot began is still matched and counted, and the write conflicts; it is not skipped as gone
- An INSERT of a key whose row the snapshot sees, but another transaction deleted and committed after the snapshot began, while the row was not yet written to a volume on disk, is neither refused as a duplicate nor skipped by `ON CONFLICT DO NOTHING`: it inserts the row, and its COMMIT fails with `write_conflict`, whatever the key and whether the row was changed before its delete. A key whose row is still live, changed or inserted again since, is refused at the statement, and `DO NOTHING` skips it. When the row was already written to a volume on disk, the INSERT fails at the statement with `write_conflict` instead, as an UPDATE or DELETE of that row does. `INSERT ... SELECT` and an UPDATE that sets the primary key end the same way
- An UPDATE or DELETE whose WHERE matches, as the snapshot sees it, a row already written to a volume on disk that another transaction changed after it began may fail at that statement instead, with the same retryable `write_conflict`; it does not report 0 rows

After this statement conflict, the transaction stays open and can still write to an unaffected row. Repeating the same write in that transaction still uses the old snapshot and hits the same conflict. To retry the write against the new version, finish the old transaction and begin a new SNAPSHOT transaction.

This ensures that concurrent transactions cannot overwrite each other's changes without detection.

### Updates That Leave a Row As It Is

An UPDATE, or the update of an upsert (`INSERT ... ON CONFLICT DO UPDATE`, `ON DUPLICATE KEY UPDATE`), may match a row and leave every value it assigns stored as it already is, as `SET v = v` does. Such a row is not written: it gets no new version, no index change and no WAL record. The transaction still holds the row until it ends, so another transaction's write to it fails with `write_conflict` while the transaction is open and until its commit is visible.

Because nothing was written, the row does not conflict after the commit. A SNAPSHOT transaction that began before that commit can still write the row; it conflicts only if a write that changed a value committed since it began. For a SNAPSHOT transaction that leaves a row as it is, a change committed since it began fails the statement itself, not its COMMIT. An upsert that leaves its row as it is still counts it as updated and returns it through RETURNING.

An application that relies on a write conflict to serialize transactions through a control row must change a value of that row, for example by incrementing a counter. Which UPDATE forms skip the write is not part of the contract. A foreign key action writes only the child rows whose value it changes; a child row it would leave as it is is neither written nor held.

### Types of Conflicts

Conflicts are detected in the following scenarios:

- **Uncommitted Rows** (both levels) - When a write meets a row another open transaction changed
- **Write-Write Conflicts** (SNAPSHOT only) - When a row the transaction writes was committed by another transaction after it began
- **Primary Key Conflicts** - When two transactions try to insert rows with the same primary key
- **Unique Constraint Conflicts** - When an insert or update violates a unique constraint

## Implementation Details

The transaction isolation in Stoolap is implemented in the following key components:

- `src/storage/mvcc/engine.rs` - Contains the transaction creation and management logic
- `src/storage/mvcc/transaction.rs` - Implements the transaction interface with isolation level management
- `src/storage/mvcc/version_store.rs` - Manages versioned data
- `src/executor/query.rs` - Handles SQL statement execution and isolation level parsing

## Best Practices

- Transactions should be kept short to minimize conflicts
- Use explicit transactions for operations that need to be atomic
- Consider your specific application's needs when deciding between READ COMMITTED and SNAPSHOT:
  - **READ COMMITTED** is good for most OLTP workloads, offering better concurrency
  - **SNAPSHOT** is useful for analytical queries that need a consistent point-in-time view
- Use session-wide isolation levels for applications with consistent isolation requirements
- Use transaction-specific isolation levels when you need different isolation guarantees for specific operations

## Examples

### Basic Transaction with Default Isolation

```sql
BEGIN;
UPDATE accounts SET balance = balance - 100 WHERE id = 1;
UPDATE accounts SET balance = balance + 100 WHERE id = 2;
COMMIT;
```

### Transaction with Specific Isolation Level

```sql
-- Use SNAPSHOT isolation for a consistent analytical query
BEGIN TRANSACTION ISOLATION LEVEL SNAPSHOT;
SELECT category, SUM(amount) FROM sales GROUP BY category;
SELECT COUNT(*) FROM products WHERE active = true;
COMMIT;
```

### Session-wide Isolation Level Setting

```sql
-- Set session to use SNAPSHOT isolation by default
SET isolation_level = 'SNAPSHOT';

-- All subsequent transactions will use SNAPSHOT isolation
BEGIN;
SELECT * FROM inventory WHERE quantity > 0;
UPDATE inventory SET quantity = quantity - 1 WHERE product_id = 123;
COMMIT;

-- Reset to default
SET isolation_level = 'READ COMMITTED';
```

### Transaction with Rollback

```sql
BEGIN;
UPDATE accounts SET balance = balance - 100 WHERE id = 1;
-- Something went wrong
ROLLBACK;
```

### Write-Write Conflict Example

```sql
-- Connection 1
BEGIN TRANSACTION ISOLATION LEVEL SNAPSHOT;
SELECT balance FROM accounts WHERE id = 1; -- Returns 1000

-- Connection 2
BEGIN TRANSACTION ISOLATION LEVEL SNAPSHOT;
SELECT balance FROM accounts WHERE id = 1; -- Returns 1000

-- Connection 1
UPDATE accounts SET balance = 900 WHERE id = 1;
COMMIT; -- Success

-- Connection 2
UPDATE accounts SET balance = 800 WHERE id = 1;
COMMIT; -- Fails with: write conflict: row 1 of table 'accounts' was modified by another transaction
```

In this example, both transactions read the same initial value (1000) but Connection 2's commit fails because Connection 1 already modified the row after Connection 2's transaction began.

## Performance Characteristics

### Lock-Free Design

- **No table-level locks** - SNAPSHOT isolation commits without global synchronization
- **Concurrent writers** - Multiple transactions can commit simultaneously
- **Version chain traversal** - Efficient backward traversal to find visible versions
- **Automatic cleanup** - Old versions garbage collected when no longer needed

### Memory Management

- Version chains built from WAL replay during recovery
- Only latest version persisted to disk snapshots
- Old versions automatically cleaned up based on active transaction needs

## Limitations

- Long-running transactions prevent garbage collection of old versions
- Extremely high concurrency on the same rows may lead to frequent conflicts in SNAPSHOT isolation
- Each connection maintains its own default isolation level set by `SET isolation_level`
