---
layout: doc
title: Upsert (ON CONFLICT / ON DUPLICATE KEY)
category: SQL Features
order: 11
---

# Upsert (ON CONFLICT / ON DUPLICATE KEY)

Stoolap supports both PostgreSQL-style `ON CONFLICT` and MySQL-style `ON DUPLICATE KEY UPDATE` for upsert operations. Both work with INSERT ... VALUES and INSERT ... SELECT.

## Syntax

### PostgreSQL Style (ON CONFLICT)

```sql
-- Upsert: update on conflict
INSERT INTO table_name (column1, column2, ...)
VALUES (value1, value2, ...)
ON CONFLICT (conflict_column1, ...) DO UPDATE SET
    column1 = EXCLUDED.column1,
    column2 = expression;

-- Update only the conflicting rows the WHERE keeps
INSERT INTO table_name (column1, column2, ...)
VALUES (value1, value2, ...)
ON CONFLICT (conflict_column1, ...) DO UPDATE SET
    column1 = EXCLUDED.column1
WHERE condition;

-- Skip duplicates silently
INSERT INTO table_name (column1, column2, ...)
VALUES (value1, value2, ...)
ON CONFLICT (conflict_column1, ...) DO NOTHING;

-- DO NOTHING without specifying conflict target (any constraint)
INSERT INTO table_name (column1, column2, ...)
VALUES (value1, value2, ...)
ON CONFLICT DO NOTHING;
```

### MySQL Style (ON DUPLICATE KEY UPDATE)

```sql
INSERT INTO table_name (column1, column2, ...)
VALUES (value1, value2, ...)
ON DUPLICATE KEY UPDATE
    column1 = EXCLUDED.column1,
    column2 = expression;
```

Both styles are triggered when:
- A primary key conflict occurs
- A unique index conflict occurs (single or composite)

The proposed row is checked before its conflict is looked for. A row the table refuses, such as one with NULL in a NOT NULL column, fails the statement even when its key already exists, so `DO UPDATE` and `DO NOTHING` never run for it. A plain INSERT of such a row fails with the row's own error, not with the key conflict. This holds whether the existing row is still in memory or already in a frozen volume.

## EXCLUDED Pseudo-Table

Use `EXCLUDED.column_name` to reference the values from the attempted INSERT row. This works with both syntax styles.

```sql
-- Use incoming values in the update
INSERT INTO products (id, name, price)
VALUES (1, 'Updated Name', 29.99)
ON CONFLICT (id) DO UPDATE SET
    name = EXCLUDED.name,
    price = EXCLUDED.price;

-- Mix EXCLUDED with expressions
INSERT INTO inventory (product_id, quantity)
VALUES (101, 25)
ON CONFLICT (product_id) DO UPDATE SET
    quantity = quantity + EXCLUDED.quantity;
```

## Examples

### ON CONFLICT DO UPDATE SET

```sql
CREATE TABLE users (
    id INTEGER PRIMARY KEY,
    username TEXT NOT NULL,
    email TEXT
);

INSERT INTO users VALUES (1, 'alice', 'alice@example.com');

-- Upsert with PostgreSQL syntax
INSERT INTO users VALUES (1, 'alice_new', 'newalice@example.com')
ON CONFLICT (id) DO UPDATE SET
    username = EXCLUDED.username,
    email = EXCLUDED.email;
-- Result: id=1, username='alice_new', email='newalice@example.com'
```

### ON CONFLICT DO NOTHING

```sql
CREATE TABLE items (id INTEGER PRIMARY KEY, name TEXT);

INSERT INTO items VALUES (1, 'apple');
INSERT INTO items VALUES (2, 'banana');

-- Silently skip the duplicate
INSERT INTO items VALUES (1, 'cherry')
ON CONFLICT DO NOTHING;
-- Result: 2 rows (apple, banana), cherry was skipped
```

### With Composite Unique Constraint

```sql
CREATE TABLE metrics (
    id INTEGER PRIMARY KEY AUTO_INCREMENT,
    host TEXT NOT NULL,
    metric TEXT NOT NULL,
    value FLOAT NOT NULL,
    UNIQUE(host, metric)
);

INSERT INTO metrics (host, metric, value) VALUES ('server1', 'cpu', 45.0);

-- Same (host, metric) pair triggers update
INSERT INTO metrics (host, metric, value)
VALUES ('server1', 'cpu', 88.0)
ON CONFLICT (host, metric) DO UPDATE SET value = EXCLUDED.value;
-- Result: value updated to 88.0
```

### Updating with Expressions

```sql
CREATE TABLE counters (id INTEGER PRIMARY KEY, name TEXT, count INTEGER);

INSERT INTO counters VALUES (1, 'visits', 10);

-- Increment count on conflict
INSERT INTO counters VALUES (1, 'visits', 5)
ON CONFLICT (id) DO UPDATE SET count = count + EXCLUDED.count;
-- Result: count = 15 (10 + 5)
```

### INSERT ... SELECT with Upsert

```sql
CREATE TABLE staging (host TEXT, metric TEXT, value FLOAT);
CREATE TABLE metrics (
    id INTEGER PRIMARY KEY AUTO_INCREMENT,
    host TEXT NOT NULL,
    metric TEXT NOT NULL,
    value FLOAT NOT NULL,
    UNIQUE(host, metric)
);

INSERT INTO metrics (host, metric, value) VALUES ('s1', 'cpu', 50.0);

INSERT INTO staging VALUES ('s1', 'cpu', 88.0);
INSERT INTO staging VALUES ('s1', 'mem', 72.0);

-- Bulk upsert from staging
INSERT INTO metrics (host, metric, value)
SELECT host, metric, value FROM staging
ON CONFLICT (host, metric) DO UPDATE SET value = EXCLUDED.value;
-- Result: cpu updated to 88.0, mem inserted as 72.0
```

### INSERT ... SELECT with DO NOTHING

```sql
-- Skip duplicates during bulk import
INSERT INTO dst (id, name)
SELECT id, name FROM src
ON CONFLICT DO NOTHING;
```

### With CTE

```sql
INSERT INTO target (id, name, score)
WITH src AS (
    SELECT id, name, score FROM source WHERE active = TRUE
)
SELECT id, name, score FROM src
ON CONFLICT (id) DO UPDATE SET
    name = EXCLUDED.name,
    score = EXCLUDED.score;
```

### MySQL-Style Syntax

Both styles produce the same behavior:

```sql
-- These are equivalent:
INSERT INTO t (id, val) VALUES (1, 'x')
ON CONFLICT (id) DO UPDATE SET val = EXCLUDED.val;

INSERT INTO t (id, val) VALUES (1, 'x')
ON DUPLICATE KEY UPDATE val = EXCLUDED.val;
```

## How It Works

1. Stoolap attempts the INSERT operation normally
2. If a unique constraint violation occurs (primary key, unique index, or composite unique):
   - **DO UPDATE SET**: identifies the conflicting row and updates specified columns
   - **DO NOTHING**: silently skips the row
3. `EXCLUDED.column` references resolve to the values from the attempted insert row

## Use Cases

1. **Upsert Operations**: Insert if a record doesn't exist, otherwise update it
2. **Bulk Data Import**: Use INSERT ... SELECT with ON CONFLICT for efficient batch upserts
3. **Metrics Collection**: Accumulate or overwrite time-series data with composite unique keys
4. **Idempotent Operations**: Use DO NOTHING for safe retry/replay of INSERT batches
5. **Data Synchronization**: Merge data from staging tables into production tables

## Considerations

1. **Multiple Unique Constraints**: A violation of any unique constraint triggers the conflict action.

2. **Performance**: Upsert performs better than separate SELECT + INSERT/UPDATE, as it avoids multiple roundtrips.

3. **Auto-increment Behavior**: When an insert is converted to an update, it does not consume an auto-increment value.

4. **EXCLUDED pseudo-table**: Use `EXCLUDED.column` to reference incoming insert values. Without EXCLUDED, column names in the SET clause refer to the existing row in the target table.

5. **Conflict target**: The column list in ON CONFLICT (...) is optional for DO NOTHING. For DO UPDATE SET, it documents which constraint you expect to conflict on.

   A `WHERE` after `DO UPDATE SET` reads the existing row by its column names and the proposed one through `EXCLUDED`. A conflicting row for which it is FALSE or NULL keeps its values, and the statement neither counts it among the rows affected nor returns it by `RETURNING`: `INSERT INTO t VALUES (1, 5) ON CONFLICT (id) DO UPDATE SET v = EXCLUDED.v WHERE EXCLUDED.v > t.v` changes row 1 only when 5 is greater than its `v`. `ON DUPLICATE KEY UPDATE` takes no `WHERE`.

6. **One row met more than once**: The rows of one statement are applied in order, each against the table as the earlier rows left it, so a later row may conflict with a row an earlier one inserted or updated. `ON DUPLICATE KEY UPDATE` updates that row again: `INSERT INTO t VALUES (1, 'a'), (1, 'b') ON DUPLICATE KEY UPDATE v = 'b'` leaves `v = 'b'`. `ON CONFLICT (...) DO UPDATE` refuses it: `INSERT INTO t VALUES (1, 'a'), (1, 'b') ON CONFLICT (id) DO UPDATE SET v = EXCLUDED.v` fails with `ON CONFLICT DO UPDATE cannot affect a row a second time in one statement` and writes nothing. `ON CONFLICT DO NOTHING` skips the later row. Subqueries in the statement still read the tables as the statement found them (see [Subqueries in ON CONFLICT]({% link _docs/sql-features/subqueries.md %}#subqueries-in-on-conflict)).

7. **A key another transaction commits first**: another transaction can commit one of the statement's keys after the statement read the table and before it commits. Outside a transaction, `DO UPDATE` and `ON DUPLICATE KEY UPDATE` then run the statement once more, when the key is one the conflict target names; the second run reads the tables again and evaluates its expressions again. Once the application has registered a function of its own, in any statement or database of the process, the statement is not run again, so nothing that function did in the first run is done twice: it fails with the constraint error and writes none of its rows, as a SELECT that a `TRUNCATE` or `DROP` overtook is not run again either. `DO NOTHING`, and a key the conflict target does not name, fail with the constraint error and write none of the statement's rows, as does a second run that meets the same race. Inside a transaction, the COMMIT fails with the constraint error and the transaction is rolled back. If the other transaction's insert or delete of that primary key is still committing and its row is in memory, the commit fails with a write conflict instead, which may be retried. A row a bulk load such as `COPY` writes straight into a volume, or a `UNIQUE` column's value, that another transaction is still committing can fail with the constraint error instead.

8. **A key another transaction is committing**: when the statement meets a key whose row another transaction is committing but has not yet committed, or rolled back after the statement looked the key up, it fails with a write conflict, which may be retried, instead of counting the key as taken: `DO NOTHING` does not skip it and `DO UPDATE` does not update it. When the conflict target names columns, an index of the table created, dropped or rebuilt, or a column of one renamed, while the statement handles a unique key conflict makes it fail with `SchemaChanged`, which may be retried as well; without a target every unique key conflict is handled, whichever index raised it.
