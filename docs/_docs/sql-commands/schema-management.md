---
layout: doc
title: Schema Management in Stoolap
category: SQL Commands
order: 2
---

# Schema Management in Stoolap

This document covers Stoolap's schema management capabilities, including table creation, alteration, and handling of primary keys, indexes, and data types.

## Tables and Schemas

Stoolap provides standard SQL DDL (Data Definition Language) statements for managing database schemas.

### Creating Tables

Tables can be created using the standard `CREATE TABLE` syntax:

```sql
CREATE TABLE users (
    id INTEGER PRIMARY KEY,
    username TEXT NOT NULL,
    email TEXT,
    created_at TIMESTAMP,
    is_active BOOLEAN
);
```

### Table Constraints

When creating tables, you can specify the following constraints:

- **PRIMARY KEY** - Define a primary key constraint on one or more columns
- **NOT NULL** - Enforce that a column cannot contain NULL values
- **UNIQUE** - Enforce uniqueness on a column (also available via `CREATE UNIQUE INDEX`)
- **DEFAULT** - Specify a default value for a column. The value ends before `AND` and `OR`, and a `NOT NULL` after it is the column's constraint: `DEFAULT 0 NOT NULL` is a default and a NOT NULL. `NOT IN`, `NOT BETWEEN` and `NOT LIKE` read as part of the value, so `DEFAULT 1 NOT IN (2, 3)` is one default. A value using `AND` or `OR` is written in parentheses: `DEFAULT (TRUE AND FALSE)`
- **NULL** - The column takes NULL, as it does without the keyword; `NULL` and `NOT NULL` on one column are refused
- **CHECK** - Define a check constraint expression over the row, on a column or on the table (see [CHECK]({% link _docs/data-types/data-types.md %}#check))
- **REFERENCES** - Define a foreign key constraint referencing another table (see [Foreign Keys]({% link _docs/sql-features/foreign-keys.md %}))

Column constraints may be written in any order, in CREATE TABLE and in ALTER TABLE ADD COLUMN.

```sql
CREATE TABLE orders (
    id INTEGER PRIMARY KEY,
    customer_id INTEGER REFERENCES customers(id) ON DELETE CASCADE,
    amount FLOAT NOT NULL,
    status TEXT DEFAULT 'pending'
);

-- Table-level FOREIGN KEY constraint
CREATE TABLE order_items (
    id INTEGER PRIMARY KEY,
    order_id INTEGER,
    FOREIGN KEY(order_id) REFERENCES orders(id) ON DELETE CASCADE
);
```

### Clustered Tables

A table can declare the order its rows are kept in once they are sealed into cold volumes. `CLUSTER BY` names one or more columns of the table; rows with equal leading values sit together on disk, ordered by the columns that follow.

```sql
CREATE TABLE ticks (
    id INTEGER PRIMARY KEY,
    exchange TEXT NOT NULL,
    symbol TEXT NOT NULL,
    time TIMESTAMP NOT NULL,
    price FLOAT
) CLUSTER BY (exchange, symbol, time);
```

Queries that filter on a prefix of the key and read a range of the last column touch only the volume row groups that hold those rows, instead of every row group of the table. Rows in the hot buffer are unaffected: the order applies when the checkpoint cycle seals them, and compaction keeps it when it merges volumes.

The key columns must have an order, so `JSON` and `VECTOR` columns cannot be part of it. A key column cannot be dropped with `ALTER TABLE ... DROP COLUMN` or changed to one of those types; dropping another column keeps the key on the same columns. `SHOW CREATE TABLE` shows the clause, and a snapshot restore or a reopen keeps it. Tables without the clause keep their rows in row id order, as before.

An existing table gets a key, or a new one, with `ALTER TABLE`:

```sql
ALTER TABLE ticks CLUSTER BY (exchange, symbol, time);
```

The volumes sealed before the change stay readable as they are; rows sealed from then on take the key order, and the checkpoint cycles that follow rewrite the older volumes into key order through compaction, at most `compact_threshold` of them per cycle so a large table is reclustered in bounded steps. Until a volume's turn comes, queries on its rows answer as before, without the locality the key gives.

A table drops its key with `DROP CLUSTER BY`:

```sql
ALTER TABLE ticks DROP CLUSTER BY;
```

Rows sealed from then on are kept in row id order again, and the checkpoint cycles that follow rewrite the volumes sealed under the key back into row id order, in the same bounded steps. This works for a table without a primary key too, whose row ids are internal and cannot be named in a key. A column named `cluster` is still dropped with `ALTER TABLE ... DROP cluster`.

### Altering Tables

Tables can be modified after creation using `ALTER TABLE` statements:

```sql
-- Add a new column
ALTER TABLE users ADD COLUMN last_login TIMESTAMP;

-- Drop a column
ALTER TABLE users DROP COLUMN is_active;

-- Rename a table
ALTER TABLE users RENAME TO system_users;
```

## Data Types

Stoolap supports the following data types:

### Numeric Types
- **INTEGER** - Signed integer number
- **FLOAT** - Floating-point number

### String Types
- **TEXT** - Variable-length character string

### Date and Time Types
- **TIMESTAMP** - Date and time

### Boolean Type
- **BOOLEAN** - True or false value

### Special Types
- **JSON** - JSON document
- **VECTOR(N)** - Fixed-dimension floating-point vector (see [Vector Search]({% link _docs/data-types/vector-search.md %}))

## Primary Keys

Primary keys uniquely identify rows in a table:

```sql
-- Single-column primary key
CREATE TABLE products (
    product_id INTEGER PRIMARY KEY,
    name TEXT
);

-- Composite primary key
CREATE TABLE order_items (
    order_id INTEGER,
    product_id INTEGER,
    quantity INTEGER,
    PRIMARY KEY (order_id, product_id)
);
```

A table has one primary key: CREATE TABLE refuses a second PRIMARY KEY, written on a column or on the table, with `table 't' has more than one PRIMARY KEY`.

## Indexes

Stoolap provides several index types for optimizing queries.

### Creating Indexes

```sql
-- Create a B-tree index
CREATE INDEX idx_user_email ON users (email);

-- Create a unique index
CREATE UNIQUE INDEX idx_unique_username ON users (username);

-- Create a multi-column index
CREATE INDEX idx_name_created ON products (name, created_at);
```

### Index Types

Stoolap supports multiple index implementations:

1. **B-tree Indexes** - For numeric, timestamp and text columns, supporting equality, range queries and ordering
2. **Hash Indexes** - For JSON columns, or any column with `USING HASH`, optimized for equality lookups
3. **Bitmap Indexes** - For boolean columns and low-cardinality data
4. **HNSW Indexes** - For vector columns, approximate nearest neighbor search (see [Vector Search]({% link _docs/data-types/vector-search.md %}))
5. **Multi-column Indexes** - For queries that filter on multiple columns together

### ALTER TABLE

Modify an existing table's structure:

```sql
-- Add a new column
ALTER TABLE users ADD COLUMN status TEXT DEFAULT 'active';

-- Drop a column
ALTER TABLE users DROP COLUMN status;

-- Rename a column
ALTER TABLE users RENAME COLUMN name TO full_name;

-- Modify a column's type
ALTER TABLE users MODIFY COLUMN age FLOAT;

-- Rename a table
ALTER TABLE users RENAME TO app_users;
```

An added column takes its DEFAULT in every row the table already holds, or NULL without one. A `NOT NULL` column with no DEFAULT (or `DEFAULT NULL`) is therefore refused while the table holds rows, sealed ones included, and added to a table without rows. A transaction that wrote rows to the table before the column was added cannot commit them.

### Dropping Indexes

```sql
DROP INDEX idx_user_email;

-- Or with explicit table name
DROP INDEX idx_user_email ON users;
```

## Schema Information

Stoolap provides system tables and commands to query schema information:

### SHOW Commands

```sql
-- List all tables
SHOW TABLES;

-- Show table creation statement (includes structure)
SHOW CREATE TABLE users;

-- Show indexes for a table
SHOW INDEXES FROM users;
```

## Implementation Details

Under the hood, Stoolap's schema management is implemented with the following components:

- Table metadata is stored in a structured format that tracks column definitions, constraints, and indexes
- Schema changes are performed atomically, ensuring consistency
- The parser and executor collaborate to implement DDL operations
- Reads never wait for `CREATE INDEX`. Commits that write the table wait while the new index is filled from the table's rows in memory (every row of an in-memory database, the rows not yet written to disk otherwise), so the index holds every committed row and judges every later commit. A `UNIQUE` index reads the keys of the rows already on disk before that, with commits running. An HNSW index also takes the vectors of the rows on disk while commits wait, so on a table with rows on disk, commits wait while its whole graph is built

## Best Practices

- Define primary keys for all tables to ensure row uniqueness
- Create indexes on columns frequently used in WHERE clauses and join conditions
- Use appropriate data types to optimize storage and query performance
- Consider using multi-column indexes for queries that filter on multiple columns
- Avoid excessive indexing, as it can impact write performance

## Limitations

- Certain ALTER TABLE operations may require significant processing time on large tables
- Currently, online schema changes for large tables may temporarily block writes
- There are limits on the number of columns and indexes per table for performance reasons
- A table name names a directory of the database, so it takes at most 255 bytes and cannot be `.` or `..` or hold `/`, `\` or NUL; `CREATE TABLE` and `ALTER TABLE ... RENAME TO` refuse one that does. The name of an HNSW index names a file the same way and takes at most 226 bytes.
- Every other name (a column, an index, a view, the index a `UNIQUE` or foreign key column gets), the text of a `CHECK` or `DEFAULT` and a column's default value take at most 65,535 bytes. The name of a column `ALTER TABLE ... ADD COLUMN` adds takes at most 65,533 bytes in lowercase, as the table's history keeps it with a two-byte mark. The text counted is the one stored, which writes each operator in parentheses, so it is longer than the text written. A statement past a limit is refused before it changes anything.