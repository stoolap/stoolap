---
layout: doc
title: ALTER TABLE
category: SQL Features
order: 18
---

# ALTER TABLE

ALTER TABLE modifies the structure of an existing table. All ALTER TABLE operations are crash-safe with full WAL durability and volume recovery support.

## ADD COLUMN

Add a new column to an existing table:

```sql
ALTER TABLE users ADD COLUMN last_login TIMESTAMP;
ALTER TABLE users ADD COLUMN score INTEGER;
ALTER TABLE users ADD COLUMN level INTEGER NOT NULL DEFAULT 1 CHECK (level BETWEEN 1 AND 10);
```

Existing rows receive the column's DEFAULT, or NULL without one, whether they are still in memory or already in a frozen volume. The new column takes NOT NULL, DEFAULT and CHECK. The CHECK may read other columns of the row, as in CREATE TABLE. Before the column is added the CHECK is run over every row the table holds, with the new column holding the value the row receives; a row that fails it refuses the statement with `CHECK constraint failed`. A table with no rows takes any CHECK. A UNIQUE, PRIMARY KEY, AUTO_INCREMENT or REFERENCES constraint is refused with an error, and so is a DEFAULT or CHECK holding a subquery, an aggregate or a window function, a DEFAULT the column's type cannot read (`cannot convert value 'banana' to Timestamp for column 'd'`), or a TIMESTAMP default outside the range a table stores (`1677-09-21` to `2262-04-11`). A refused statement leaves the table unchanged. Subsequent inserts can provide values for the new column:

A column may be added under a name another column had before it was renamed or dropped. The new column begins where it is added: the rows from before read its DEFAULT, or NULL, and never the values the earlier column of that name held. A release before this rule let such a column read the earlier column's values for rows already in a frozen volume; a column added that way by such a release keeps reading as it did after an upgrade, and the rule holds for every column added from then on. That includes a table in which v0.4.0 or v0.4.1 renamed a column, once the open has written its volumes again (see [Tables renamed by v0.4.0 or v0.4.1](../architecture/persistence#tables-renamed-by-v040-or-v041)).

```sql
INSERT INTO users (id, name, score) VALUES (1, 'Alice', 100);
```

## DROP COLUMN

Remove a column from a table:

```sql
ALTER TABLE users DROP COLUMN last_login;
```

The column data is physically removed from the rows in memory at once; a frozen volume drops it at its next compaction. Queries referencing the dropped column will return an error. A column that another column's CHECK or a table CHECK reads cannot be dropped: the statement fails and names the CHECK.

## RENAME COLUMN

Rename an existing column:

```sql
ALTER TABLE users RENAME COLUMN old_name TO new_name;
```

Data is preserved. The old name is no longer accessible after the rename. Every CHECK that reads the column is rewritten to the new name. A rename is refused when a CHECK would no longer read back as written: when the new name, written into the CHECK, would read as a different expression (`"2 + x"` reads as an addition) or another column, or when another name in a CHECK would then read a different column.

## MODIFY COLUMN

Change a column's data type or nullability:

```sql
-- Change column type
ALTER TABLE products MODIFY COLUMN price TEXT;

-- Allow NULL values on a previously NOT NULL column
ALTER TABLE config MODIFY COLUMN value INTEGER;
```

The definition names the type and, with NOT NULL, the nullability. It may also carry a DEFAULT and a CHECK:

```sql
-- New rows take 0 when no price is written; the rows already there are not touched
ALTER TABLE products MODIFY COLUMN price FLOAT DEFAULT 0;

-- Taken only when every row of the table passes it
ALTER TABLE products MODIFY COLUMN price FLOAT CHECK (price >= 0);
```

A DEFAULT or CHECK the definition does not write stays as it is, so a change of type keeps both. A DEFAULT written replaces the column's default (`DEFAULT NULL` leaves it without one), and a CHECK written replaces the column's CHECK. The CHECK may read other columns of the row, as in CREATE TABLE. Before it is taken it is run over every row the table holds, in memory and in the frozen volumes, with the column already in its new type; a row that fails it refuses the statement with `CHECK constraint failed` and the table is left unchanged. A UNIQUE, PRIMARY KEY, AUTO_INCREMENT or REFERENCES constraint in the definition is refused with an error such as `ALTER TABLE MODIFY COLUMN does not take a UNIQUE constraint`.

A function a CHECK calls runs while ADD COLUMN or MODIFY COLUMN judges the rows. A DDL statement, `PRAGMA CHECKPOINT`, `PRAGMA SNAPSHOT`, `PRAGMA RESTORE` or a close of the database it starts through another handle of the same database is refused with `... inside a function another DDL statement calls`.

Every existing value is converted to the new type, in memory and in the frozen volumes, before the statement returns. A value the new type cannot hold becomes NULL. The change is refused, with the table left as it was, when:

- the column is the primary key, a foreign key column, or a column a foreign key references;
- an index on the column cannot hold the new type (an HNSW index holds only vectors of a known dimension);
- a converted value is NULL and the column is NOT NULL;
- a converted row fails a CHECK that reads the column: the column's own, another column's, or a table CHECK (for example `7.4` changed to INTEGER under `CHECK (v <> 7)`). A value converted to NULL passes;
- the column becomes a TIMESTAMP and a converted value, or the default an added column gave the rows before it, is a time no table stores: outside years 0000 to 9999, or with digits below a microsecond outside `1680-01-01` to `2254-01-01`. An earlier copy of an updated or deleted row, which only a transaction older than the change still reads, takes NULL instead;
- two rows would hold the same key of a UNIQUE index once converted (for example `'7'` and `'07'` changed to INTEGER);
- the column becomes a VECTOR of another dimension and a row holds a vector of the old one (values are never padded or cut).

The table is closed while the change runs: other statements on it return `SchemaChanged` until it finishes. Once the statement returns, the change survives a crash whatever the `sync_mode`.

## ALTER COLUMN ... DROP DEFAULT / DROP CHECK

Take a column's default or its CHECK away without restating its type:

```sql
ALTER TABLE products ALTER COLUMN price DROP DEFAULT;
ALTER TABLE products ALTER COLUMN price DROP CHECK;
```

The COLUMN keyword is optional. The column keeps its type, its NOT NULL and its rows; no row is rewritten.

- `DROP DEFAULT` leaves the column with `DEFAULT NULL`, which is how DESCRIBE and SHOW CREATE TABLE then show it: a row inserted without a value gets NULL, and a NOT NULL column needs its value written. Rows that took the old default keep it.
- `DROP CHECK` removes the CHECK written on the column. A table CHECK and the CHECKs of other columns stay, also those that read this column.

Dropping what the column does not have succeeds and changes nothing. A column the table lacks is an error. Like MODIFY COLUMN, the statement closes the table while it runs and survives a crash once it returns.

## RENAME TABLE

Rename an entire table:

```sql
ALTER TABLE users RENAME TO system_users;
```

All data is accessible via the new name. The old table name is no longer valid. The new name may not be one a table or a view already holds.

A table created by a version that did not give tables ids has none until the database has been opened once after a clean close. Renaming it before that is an error that says to close the database and open it again; nothing is changed.

## AUTO_INCREMENT

Set the next id a table's `AUTO_INCREMENT` column generates:

```sql
ALTER TABLE orders AUTO_INCREMENT = 1000;
INSERT INTO orders (item) VALUES ('first');   -- id = 1000
```

The `=` is optional, and `AUTOINCREMENT` is accepted as well. The value is a positive integer.

A value at or below the largest id a row of the table holds sets the next id to one past that row, so the counter can go down to reuse ids of deleted rows and ids a rolled-back insert took:

```sql
DELETE FROM orders WHERE id >= 1000;
ALTER TABLE orders AUTO_INCREMENT = 1;
INSERT INTO orders (item) VALUES ('next');    -- id = largest remaining id + 1
```

A row whose deletion has not committed yet still counts, and so does a deleted row already moved to cold storage, until compaction drops it. Lowering the counter returns an error while another transaction, or the current one, holds inserted rows of the table it has not committed; raising it does not. A table without an `AUTO_INCREMENT` column returns an error.

The change takes effect at once and a ROLLBACK of an open transaction does not undo it. It survives a reopen and a crash. TRUNCATE TABLE starts the ids at 1 again.

## Persistence

All ALTER TABLE operations are recorded in the WAL and survive crash recovery:

1. The schema change is applied immediately
2. A DDL entry is written to the WAL
3. On recovery, the WAL replays the ALTER TABLE operation
4. Snapshots include the updated schema

This means ALTER TABLE changes persist correctly even if the database crashes immediately after the operation.

If recording an ADD, DROP, RENAME, or MODIFY COLUMN operation in the WAL fails, the engine restores the previous schema and frozen-volume mappings. Reads can continue against that schema. A WAL write or sync failure still requires closing and reopening the database before further writes.

A MODIFY COLUMN whose WAL record may or may not have been written (the failed write could not be cut back), or whose table manifest could not be written after the record, returns an error and leaves the table closed until the database is reopened. The reopen finishes the change from the WAL, or finds it was never written.

## Concurrent statements

In a file database, a statement can return `SchemaChanged` if column DDL overlaps its capture of the schema and frozen-volume mappings. The engine rejects the mixed view instead of waiting for the ALTER to finish. A new statement can proceed after the ALTER completes.

A single-table SELECT can also return `SchemaChanged` if concurrent DDL invalidates its plan while it is being rebuilt. This applies to both in-memory and file databases. Retry the SELECT after the ALTER completes.

A transaction that wrote rows to a table before another connection added or dropped one of its columns cannot commit those rows: its COMMIT returns `SchemaChanged` and the transaction rolls back. The rows were written with the columns as they were, and the table now lays its rows out as the columns are.

`SchemaChanged` is a public Rust error variant. The C API and drivers report it as a database error and do not automatically retry statements. Applications should coordinate column DDL with concurrent work and handle this error explicitly.

## Limitations

- ALTER TABLE operations may temporarily block concurrent writes
- Composite primary key modifications are not supported
- **Frozen volume tables**: ALTER TABLE works on tables with frozen volumes. Volume data is normalized on read (new columns return NULL/DEFAULT, dropped columns are skipped). The volume is rebuilt automatically on the next checkpoint cycle
