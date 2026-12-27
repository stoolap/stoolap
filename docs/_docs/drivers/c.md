---
layout: doc
title: C API (FFI)
category: Drivers
order: 9
icon: c
---

# C API (FFI)

C API for Stoolap with opaque handles, step-based result iteration, and per-handle error messages. No external dependencies beyond the shared library and header file.

## Building

```bash
cargo build --release --features ffi
```

This produces a shared library and a C header:

| Platform | Library | Header |
|----------|---------|--------|
| Linux | `target/release/libstoolap.so` | `include/stoolap.h` |
| macOS | `target/release/libstoolap.dylib` | `include/stoolap.h` |
| Windows | `target/release/stoolap.dll` | `include/stoolap.h` |

## Linking

```bash
# Compile and link
cc -O2 -o myapp myapp.c -I include -L target/release -lstoolap

# Run (set library path)
# macOS:
DYLD_LIBRARY_PATH=target/release ./myapp
# Linux:
LD_LIBRARY_PATH=target/release ./myapp
```

For system-wide installation, copy the shared library to `/usr/local/lib` and the header to `/usr/local/include`, then run `ldconfig` (Linux) or no extra step (macOS).

## Quick Start

```c
#include "stoolap.h"
#include <stdio.h>

int main(void) {
    StoolapDB* db = NULL;
    StoolapRows* rows = NULL;

    /* Open an in-memory database */
    if (stoolap_open_in_memory(&db) != STOOLAP_OK) {
        fprintf(stderr, "Open failed: %s\n", stoolap_errmsg(NULL));
        return 1;
    }

    /* Create a table and insert data */
    stoolap_exec(db, "CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT, age INTEGER)", NULL);
    stoolap_exec(db, "INSERT INTO users VALUES (1, 'Alice', 30), (2, 'Bob', 25)", NULL);

    /* Query */
    if (stoolap_query(db, "SELECT id, name, age FROM users ORDER BY id", &rows) != STOOLAP_OK) {
        fprintf(stderr, "Query failed: %s\n", stoolap_errmsg(db));
        stoolap_close(db);
        return 1;
    }

    /* Iterate rows */
    while (stoolap_rows_next(rows) == STOOLAP_ROW) {
        int64_t id  = stoolap_rows_column_int64(rows, 0);
        const char* name = stoolap_rows_column_text(rows, 1, NULL);
        int64_t age = stoolap_rows_column_int64(rows, 2);
        printf("id=%lld name=%s age=%lld\n", (long long)id, name, (long long)age);
    }

    stoolap_rows_close(rows);
    stoolap_close(db);
    return 0;
}
```

## Handles and Ownership

The API uses four opaque handle types. Each handle is created by a specific function and must be freed by its corresponding cleanup function.

| Handle | Created by | Freed by | Notes |
|--------|-----------|----------|-------|
| `StoolapDB` | `stoolap_open`, `stoolap_open_in_memory`, `stoolap_clone` | `stoolap_close` | NULL-safe close (no-op) |
| `StoolapStmt` | `stoolap_prepare` | `stoolap_stmt_finalize` | NULL-safe finalize (no-op). Keeps the database engine alive. |
| `StoolapTx` | `stoolap_begin`, `stoolap_begin_with_isolation` | `stoolap_tx_commit` or `stoolap_tx_rollback` | Handle consumed on commit/rollback regardless of success or failure. Keeps the database engine alive. |
| `StoolapRows` | `stoolap_query`, `stoolap_query_params`, `stoolap_query_named`, `stoolap_stmt_query`, `stoolap_stmt_query_named`, `stoolap_tx_query*`, `stoolap_tx_stmt_query*` | `stoolap_rows_close` | Must be closed even after `STOOLAP_DONE`. NULL-safe close (no-op). Keeps the database engine alive while it still has the set of an `IN`, `ANY` or `ALL` subquery to read. The `*_all` functions create no rows handle. |

**Important**: `stoolap_tx_commit()` and `stoolap_tx_rollback()` free the transaction handle whether they succeed or fail. After calling either function, the `StoolapTx` pointer is invalid.

## Status Codes

| Constant | Value | Meaning |
|----------|:-----:|---------|
| `STOOLAP_OK` | 0 | Operation succeeded |
| `STOOLAP_ERROR` | 1 | Operation failed. Call the appropriate `*_errmsg()` for details |
| `STOOLAP_ROW` | 100 | `stoolap_rows_next()`: a row is available for reading |
| `STOOLAP_DONE` | 101 | `stoolap_rows_next()`: no more rows |

## Opening a Database

```c
StoolapDB* db = NULL;

/* In-memory (unique, isolated instance) */
stoolap_open_in_memory(&db);

/* In-memory via DSN */
stoolap_open("memory://", &db);

/* Named in-memory (same name shares the engine) */
stoolap_open("memory://mydb", &db);

/* File-based (persistent) */
stoolap_open("file:///path/to/mydb", &db);

/* File-based with configuration */
stoolap_open("file:///path/to/mydb?sync_mode=full&compression=on", &db);
```

See [Connection String Reference]({{ '/docs/getting-started/connection-strings/' | relative_url }}) for all configuration options.

Always check the return code. On failure, `*db` is set to NULL and the error is available via `stoolap_errmsg(NULL)`:

```c
StoolapDB* db = NULL;
if (stoolap_open("file:///nonexistent/path", &db) != STOOLAP_OK) {
    fprintf(stderr, "Failed to open: %s\n", stoolap_errmsg(NULL));
}
```

When done, close the handle:

```c
stoolap_close(db);  /* safe to call with NULL */
```

## Executing SQL

Use `stoolap_exec` for DDL and DML statements that do not return rows.

```c
/* Without parameters */
int64_t affected = 0;
stoolap_exec(db, "CREATE TABLE t (id INTEGER PRIMARY KEY, name TEXT)", NULL);
stoolap_exec(db, "INSERT INTO t VALUES (1, 'Alice'), (2, 'Bob')", &affected);
/* affected == 2 */

/* With positional parameters ($1, $2, ...) */
StoolapValue params[2] = {
    { .value_type = STOOLAP_TYPE_INTEGER, 0, { .integer = 3 } },
    { .value_type = STOOLAP_TYPE_TEXT,    0, { .text = { "Charlie", 7 } } },
};
stoolap_exec_params(db, "INSERT INTO t VALUES ($1, $2)", params, 2, &affected);
/* affected == 1 */
```

The `rows_affected` pointer may be NULL if you do not need the count. For an UPDATE it counts the rows the WHERE clause matched. `stoolap_exec_params_counts`, `stoolap_stmt_exec_counts` and `stoolap_tx_exec_params_counts` take one more pointer, `rows_changed`, which receives the matched rows whose SET changed a value (the rows affected for any other statement). A statement with RETURNING answers with its rows through the query functions, and both counts are 0:

```c
int64_t matched = 0, changed = 0;
stoolap_exec_params_counts(db, "UPDATE t SET name = 'Bob' WHERE id IN (1, 2)", NULL, 0, &matched, &changed);
/* matched == 2, changed == 1 */
```

## Querying Data

Use `stoolap_query` for SELECT statements. Iterate the result set with `stoolap_rows_next()`, then close it.

```c
StoolapRows* rows = NULL;
int32_t rc = stoolap_query(db, "SELECT id, name FROM t ORDER BY id", &rows);
if (rc != STOOLAP_OK) {
    fprintf(stderr, "Query error: %s\n", stoolap_errmsg(db));
    /* rows is NULL on error, no need to close */
}

while (stoolap_rows_next(rows) == STOOLAP_ROW) {
    int64_t id = stoolap_rows_column_int64(rows, 0);
    const char* name = stoolap_rows_column_text(rows, 1, NULL);
    printf("%lld: %s\n", (long long)id, name);
}

/* Must always close, even after STOOLAP_DONE */
stoolap_rows_close(rows);
```

With parameters:

```c
StoolapValue p = { .value_type = STOOLAP_TYPE_INTEGER, 0, { .integer = 1 } };
StoolapRows* rows = NULL;
stoolap_query_params(db, "SELECT name FROM t WHERE id = $1", &p, 1, &rows);
```

## Column Access

After a successful `stoolap_rows_next()` call, read column values by 0-based index:

| Function | Returns | Default on NULL |
|----------|---------|:---------------:|
| `stoolap_rows_column_int64(rows, i)` | `int64_t` | 0 |
| `stoolap_rows_column_double(rows, i)` | `double` | 0.0 |
| `stoolap_rows_column_text(rows, i, &len)` | `const char*` (len = full byte length) | NULL |
| `stoolap_rows_column_bool(rows, i)` | `int32_t` | 0 |
| `stoolap_rows_column_timestamp(rows, i)` | `int64_t` (nanos since epoch) | 0 |
| `stoolap_rows_column_timestamp_wide(rows, i, &secs, &nanos)` | `int32_t` status (seconds and nanos written) | `STOOLAP_ERROR` |
| `stoolap_rows_column_blob(rows, i, &len)` | `const uint8_t*` (VECTOR only, packed f32) | NULL |
| `stoolap_rows_column_is_null(rows, i)` | `int32_t` (1=NULL, 0=not) | 1 |
| `stoolap_rows_column_type(rows, i)` | `int32_t` (`STOOLAP_TYPE_*`) | `STOOLAP_TYPE_NULL` |

Metadata (available before first `stoolap_rows_next()`):

| Function | Returns |
|----------|---------|
| `stoolap_rows_column_count(rows)` | Number of columns |
| `stoolap_rows_column_name(rows, i)` | Column name (NULL if out of bounds) |
| `stoolap_rows_affected(rows)` | Rows affected (for DML results) |

### Pointer Lifetimes

| Pointer from | Valid until |
|-------------|-------------|
| `stoolap_rows_column_text()` | Next `stoolap_rows_next()` call |
| `stoolap_rows_column_blob()` | Next `stoolap_rows_next()` call |
| `stoolap_rows_column_name()` | `stoolap_rows_close()` |
| `stoolap_errmsg()`, `stoolap_errkind()` | Next API call on the same handle |
| `stoolap_stmt_sql()` | `stoolap_stmt_finalize()` |
| `stoolap_version()` | Forever (static) |

Do **not** free any of these pointers. They are managed by their parent handle.

## Prepared Statements

Prepared statements parse SQL once and reuse the cached plan. This avoids parse overhead when executing the same SQL repeatedly with different parameters.

A prepared statement keeps the underlying database engine alive. You can safely close the originating `StoolapDB` handle before finalizing the statement. The engine resources are released only when all statements (and other handles) referencing it have been finalized or closed.

```c
/* Prepare */
StoolapStmt* stmt = NULL;
stoolap_prepare(db, "INSERT INTO t VALUES ($1, $2)", &stmt);

/* Execute repeatedly */
for (int i = 100; i < 110; i++) {
    char name[32];
    snprintf(name, sizeof(name), "User_%d", i);
    StoolapValue params[2] = {
        { .value_type = STOOLAP_TYPE_INTEGER, 0, { .integer = i } },
        { .value_type = STOOLAP_TYPE_TEXT,    0, { .text = { name, strlen(name) } } },
    };
    stoolap_stmt_exec(stmt, params, 2, NULL);
}

/* Finalize when done */
stoolap_stmt_finalize(stmt);
```

Prepared queries work the same way:

```c
StoolapStmt* lookup = NULL;
stoolap_prepare(db, "SELECT name FROM t WHERE id = $1", &lookup);

StoolapValue p = { .value_type = STOOLAP_TYPE_INTEGER, 0, { .integer = 100 } };
StoolapRows* rows = NULL;
stoolap_stmt_query(lookup, &p, 1, &rows);

if (stoolap_rows_next(rows) == STOOLAP_ROW) {
    printf("Name: %s\n", stoolap_rows_column_text(rows, 0, NULL));
}
stoolap_rows_close(rows);

/* Retrieve the SQL text */
printf("SQL: %s\n", stoolap_stmt_sql(lookup));

stoolap_stmt_finalize(lookup);
```

### Batch Execution

`stoolap_stmt_exec_batch()` executes a prepared statement once per parameter row inside a single transaction. It replaces `2 + N` FFI calls (begin + N executions + commit) with a single call, reducing per-call overhead for bulk inserts and updates.

Parameters are passed as a flat row-major array: all values for row 0, then all values for row 1, and so on.

```c
StoolapStmt* stmt = NULL;
stoolap_prepare(db, "INSERT INTO t VALUES ($1, $2)", &stmt);

/* 3 rows, 2 params each = 6 StoolapValue structs */
StoolapValue params[6] = {
    /* Row 0 */
    { .value_type = STOOLAP_TYPE_INTEGER, 0, { .integer = 1 } },
    { .value_type = STOOLAP_TYPE_TEXT,    0, { .text = { "Alice", 5 } } },
    /* Row 1 */
    { .value_type = STOOLAP_TYPE_INTEGER, 0, { .integer = 2 } },
    { .value_type = STOOLAP_TYPE_TEXT,    0, { .text = { "Bob", 3 } } },
    /* Row 2 */
    { .value_type = STOOLAP_TYPE_INTEGER, 0, { .integer = 3 } },
    { .value_type = STOOLAP_TYPE_TEXT,    0, { .text = { "Charlie", 7 } } },
};

int64_t total = 0;
if (stoolap_stmt_exec_batch(db, stmt, params, 2, 3, &total) != STOOLAP_OK) {
    fprintf(stderr, "Batch failed: %s\n", stoolap_errmsg(db));
}
/* total == 3 */

stoolap_stmt_finalize(stmt);
```

On success, all rows are committed atomically. On an error before the commit, the entire batch is rolled back. The error is available via `stoolap_errmsg(db)` and `stoolap_errkind(db)`. If the commit itself fails with `wal_outcome_unknown`, the batch's outcome is unknown and the next open may still replay it, so do not run the batch again; see [Error Kinds and Retrying](#error-kinds-and-retrying).

The `total_affected` pointer may be NULL if you do not need the count. When `row_count` is 0, the function returns `STOOLAP_OK` immediately without opening a transaction. A negative `params_per_row`, or a NULL `params` with a positive `params_per_row`, returns `STOOLAP_ERROR` before anything runs.

### Statement Functions

| Function | Returns | Description |
|----------|---------|-------------|
| `stoolap_prepare(db, sql, &stmt)` | `int32_t` | Prepare a SQL statement |
| `stoolap_stmt_exec(stmt, params, len, &affected)` | `int32_t` | Execute with parameters |
| `stoolap_stmt_exec_counts(stmt, params, len, &affected, &changed)` | `int32_t` | Execute with parameters, also reporting the rows an UPDATE changed |
| `stoolap_stmt_exec_batch(db, stmt, params, params_per_row, row_count, &total)` | `int32_t` | Execute batch in a single transaction |
| `stoolap_stmt_query(stmt, params, len, &rows)` | `int32_t` | Query with parameters |
| `stoolap_stmt_exec_named(stmt, params, len, &affected)` | `int32_t` | Execute with named parameters |
| `stoolap_stmt_query_named(stmt, params, len, &rows)` | `int32_t` | Query with named parameters |
| `stoolap_stmt_sql(stmt)` | `const char*` | Get the SQL text |
| `stoolap_stmt_finalize(stmt)` | `void` | Destroy the statement (NULL-safe) |
| `stoolap_stmt_errmsg(stmt)` | `const char*` | Last error message |
| `stoolap_stmt_errkind(stmt)` | `const char*` | Kind of the last error |
| `stoolap_stmt_errretryable(stmt)` | `int32_t` | 1 if the last error is retryable |

## Transactions

Like prepared statements, a transaction keeps the underlying database engine alive. You can safely close the originating `StoolapDB` handle while a transaction is still open. The engine resources are released only after the transaction is committed or rolled back (and all other handles are closed).

### Default Isolation (Read Committed)

```c
StoolapTx* tx = NULL;
stoolap_begin(db, &tx);

stoolap_tx_exec(tx, "INSERT INTO t VALUES (10, 'In Transaction')", NULL);

/* Query within the transaction */
StoolapRows* rows = NULL;
stoolap_tx_query(tx, "SELECT * FROM t WHERE id = 10", &rows);
if (stoolap_rows_next(rows) == STOOLAP_ROW) {
    printf("Name: %s\n", stoolap_rows_column_text(rows, 1, NULL));
}
stoolap_rows_close(rows);

/* Commit (frees the tx handle) */
int32_t rc = stoolap_tx_commit(tx);
if (rc != STOOLAP_OK) {
    fprintf(stderr, "Commit failed: %s\n", stoolap_errmsg(NULL));
}
/* tx is now invalid, do not use it */
```

### Snapshot Isolation

```c
StoolapTx* tx = NULL;
stoolap_begin_with_isolation(db, STOOLAP_ISOLATION_SNAPSHOT, &tx);
/* ... operations ... */
stoolap_tx_commit(tx);
```

### Rollback

```c
StoolapTx* tx = NULL;
stoolap_begin(db, &tx);
stoolap_tx_exec(tx, "DELETE FROM t", NULL);
stoolap_tx_rollback(tx);  /* changes discarded, tx handle freed */
```

### Transaction with Parameters

```c
StoolapTx* tx = NULL;
stoolap_begin(db, &tx);

StoolapValue params[2] = {
    { .value_type = STOOLAP_TYPE_INTEGER, 0, { .integer = 20 } },
    { .value_type = STOOLAP_TYPE_TEXT,    0, { .text = { "TxUser", 6 } } },
};
stoolap_tx_exec_params(tx, "INSERT INTO t VALUES ($1, $2)", params, 2, NULL);

stoolap_tx_commit(tx);
```

### Prepared Statements in Transactions

Use `stoolap_tx_stmt_exec()` and `stoolap_tx_stmt_query()` to execute a prepared statement within a transaction. This gives both parse-once performance and transactional atomicity (all-or-nothing commit/rollback).

**Important**: Do not use `stoolap_stmt_exec()` inside a transaction block. It creates its own standalone auto-committing transaction per call, so rollback will not undo those operations.

```c
StoolapStmt* stmt = NULL;
stoolap_prepare(db, "INSERT INTO orders VALUES ($1, $2, $3)", &stmt);

StoolapTx* tx = NULL;
stoolap_begin(db, &tx);

for (int i = 0; i < 1000; i++) {
    StoolapValue params[3] = {
        { .value_type = STOOLAP_TYPE_INTEGER, 0, { .integer = i } },
        { .value_type = STOOLAP_TYPE_INTEGER, 0, { .integer = 1 } },
        { .value_type = STOOLAP_TYPE_FLOAT,   0, { .float64 = 99.99 } },
    };
    stoolap_tx_stmt_exec(tx, stmt, params, 3, NULL);
}

stoolap_tx_commit(tx);   /* all 1000 rows committed atomically */
stoolap_stmt_finalize(stmt);
```

Queries work the same way:

```c
StoolapStmt* lookup = NULL;
stoolap_prepare(db, "SELECT name FROM users WHERE id = $1", &lookup);

StoolapTx* tx = NULL;
stoolap_begin(db, &tx);

StoolapValue p = { .value_type = STOOLAP_TYPE_INTEGER, 0, { .integer = 42 } };
StoolapRows* rows = NULL;
stoolap_tx_stmt_query(tx, lookup, &p, 1, &rows);
/* ... iterate rows ... */
stoolap_rows_close(rows);

stoolap_tx_commit(tx);
stoolap_stmt_finalize(lookup);
```

### Transaction Functions

| Function | Returns | Description |
|----------|---------|-------------|
| `stoolap_begin(db, &tx)` | `int32_t` | Begin with READ COMMITTED |
| `stoolap_begin_with_isolation(db, level, &tx)` | `int32_t` | Begin with specific isolation |
| `stoolap_tx_exec(tx, sql, &affected)` | `int32_t` | Execute without params |
| `stoolap_tx_exec_params(tx, sql, params, len, &affected)` | `int32_t` | Execute with params |
| `stoolap_tx_exec_params_counts(tx, sql, params, len, &affected, &changed)` | `int32_t` | Execute with params, also reporting the rows an UPDATE changed |
| `stoolap_tx_query(tx, sql, &rows)` | `int32_t` | Query without params |
| `stoolap_tx_query_params(tx, sql, params, len, &rows)` | `int32_t` | Query with params |
| `stoolap_tx_stmt_exec(tx, stmt, params, len, &affected)` | `int32_t` | Execute prepared statement in transaction |
| `stoolap_tx_stmt_query(tx, stmt, params, len, &rows)` | `int32_t` | Query with prepared statement in transaction |
| `stoolap_tx_commit(tx)` | `int32_t` | Commit and free handle |
| `stoolap_tx_rollback(tx)` | `int32_t` | Rollback and free handle |
| `stoolap_tx_errmsg(tx)` | `const char*` | Last error message |
| `stoolap_tx_errkind(tx)` | `const char*` | Kind of the last error |
| `stoolap_tx_errretryable(tx)` | `int32_t` | 1 if the last error is retryable |

**Important**: After `stoolap_tx_commit()` or `stoolap_tx_rollback()`, the `tx` pointer is invalid regardless of the return code. On commit/rollback failure, retrieve the error with `stoolap_errmsg(NULL)`, `stoolap_errkind(NULL)` and `stoolap_errretryable(NULL)` (the global thread-local error). Every call that reports into this thread-local error (`stoolap_open*`, `stoolap_clone`, `stoolap_begin*`, `stoolap_tx_commit`, `stoolap_tx_rollback`, `stoolap_stmt_exec_batch`) clears it when it starts, so it never holds an earlier call's error.

## Parameters (StoolapValue)

Pass parameters to SQL statements using an array of `StoolapValue` structs. Each value is a tagged union:

```c
typedef struct StoolapValue {
    int32_t value_type;   /* STOOLAP_TYPE_* constant */
    int32_t _padding;     /* must be 0 */
    union {
        int64_t  integer;
        double   float64;
        int32_t  boolean;
        struct { const char*    ptr; int64_t len; } text;
        struct { const uint8_t* ptr; int64_t len; } blob;
        int64_t  timestamp_nanos;
        struct { int64_t seconds; int32_t nanos; } timestamp_wide;
    } v;
} StoolapValue;
```

### Constructing Values

```c
/* NULL */
StoolapValue v_null = { .value_type = STOOLAP_TYPE_NULL, 0, { .integer = 0 } };

/* Integer */
StoolapValue v_int = { .value_type = STOOLAP_TYPE_INTEGER, 0, { .integer = 42 } };

/* Float */
StoolapValue v_float = { .value_type = STOOLAP_TYPE_FLOAT, 0, { .float64 = 3.14 } };

/* Text (pointer + byte length, does not need null termination) */
const char* name = "Alice";
StoolapValue v_text = { .value_type = STOOLAP_TYPE_TEXT, 0, { .text = { name, 5 } } };

/* Boolean (0 = false, non-zero = true) */
StoolapValue v_bool = { .value_type = STOOLAP_TYPE_BOOLEAN, 0, { .boolean = 1 } };

/* Timestamp (nanoseconds since Unix epoch, UTC) */
StoolapValue v_ts = { .value_type = STOOLAP_TYPE_TIMESTAMP, 0, { .timestamp_nanos = 1705312200000000000LL } };

/* Any timestamp of years 0000 to 9999 (seconds since Unix epoch and nanoseconds past the second) */
StoolapValue v_far = { .value_type = STOOLAP_TYPE_TIMESTAMP_WIDE, 0, { .timestamp_wide = { -14813323200LL, 123456000 } } };

/* JSON (pointer + byte length, valid JSON text) */
const char* json = "{\"key\": \"value\"}";
StoolapValue v_json = { .value_type = STOOLAP_TYPE_JSON, 0, { .text = { json, 16 } } };

/* BLOB / Vector (packed little-endian f32 bytes, length must be a multiple of 4) */
float vec[] = { 1.0f, 2.0f, 3.0f };
StoolapValue v_blob = { .value_type = STOOLAP_TYPE_BLOB, 0, { .blob = { (const uint8_t*)vec, sizeof(vec) } } };
```

A `STOOLAP_TYPE_TEXT` value that is not valid UTF-8, and a `STOOLAP_TYPE_JSON` value that is not valid JSON (including an empty string), make the call fail with `STOOLAP_ERROR` and an error message on the handle. Nothing is executed. A NULL `ptr` passes SQL NULL.

### Named Parameters (StoolapNamedParam)

Named parameters use `:name` syntax in SQL. Pass an array of `StoolapNamedParam` structs instead of positional `StoolapValue` arrays:

```c
typedef struct StoolapNamedParam {
    const char* name;       /* Parameter name (without ':' prefix) */
    int32_t     name_len;   /* Length of name in bytes */
    int32_t     _padding;   /* must be 0 */
    StoolapValue value;     /* Parameter value */
} StoolapNamedParam;
```

```c
/* Execute with named parameters */
StoolapNamedParam params[2] = {
    { "id",   2, 0, { .value_type = STOOLAP_TYPE_INTEGER, 0, { .integer = 1 } } },
    { "name", 4, 0, { .value_type = STOOLAP_TYPE_TEXT,    0, { .text = { "Alice", 5 } } } },
};
stoolap_exec_named(db, "INSERT INTO t VALUES (:id, :name)", params, 2, NULL);

/* Query with named parameters */
StoolapNamedParam qp[1] = {
    { "id", 2, 0, { .value_type = STOOLAP_TYPE_INTEGER, 0, { .integer = 1 } } },
};
StoolapRows* rows = NULL;
stoolap_query_named(db, "SELECT name FROM t WHERE id = :id", qp, 1, &rows);
/* ... iterate rows ... */
stoolap_rows_close(rows);
```

Each `:name` of the statement is bound to its slot from the array, by name, without building a map: a named call costs what the positional one does. A name the statement reads and the array does not hold makes the call return `STOOLAP_ERROR` ("named parameter :id has no value"). A name given twice reads its last value. A name the statement does not read is ignored and its value is not converted.

Named parameters also work within transactions and with prepared statements:

```c
/* Transaction with named params */
StoolapTx* tx = NULL;
stoolap_begin(db, &tx);
stoolap_tx_exec_named(tx, "INSERT INTO t VALUES (:id, :name)", params, 2, NULL);
stoolap_tx_commit(tx);

/* Prepared statement + named params in a transaction */
StoolapStmt* stmt = NULL;
stoolap_prepare(db, "INSERT INTO t VALUES (:id, :name)", &stmt);

StoolapTx* tx2 = NULL;
stoolap_begin(db, &tx2);
for (int i = 0; i < 100; i++) {
    char name[32];
    snprintf(name, sizeof(name), "User_%d", i);
    StoolapNamedParam p[2] = {
        { "id",   2, 0, { .value_type = STOOLAP_TYPE_INTEGER, 0, { .integer = i } } },
        { "name", 4, 0, { .value_type = STOOLAP_TYPE_TEXT,    0, { .text = { name, strlen(name) } } } },
    };
    stoolap_tx_stmt_exec_named(tx2, stmt, p, 2, NULL);
}
stoolap_tx_commit(tx2);
stoolap_stmt_finalize(stmt);

/* Prepared statement + named params outside a transaction */
StoolapStmt* lookup = NULL;
stoolap_prepare(db, "SELECT name FROM t WHERE id = :id", &lookup);
StoolapRows* found = NULL;
stoolap_stmt_query_named(lookup, qp, 1, &found);
/* ... iterate found ... */
stoolap_rows_close(found);

/* Or all rows in one call, inside tx when it is not NULL */
const uint8_t* buf = NULL;
int64_t buf_len = 0;
stoolap_stmt_query_named_all(lookup, NULL, qp, 1, &buf, &buf_len);
stoolap_stmt_finalize(lookup);

/* Ad-hoc SQL + named params, all rows in one call; buf belongs to db */
stoolap_query_named_all(db, NULL, "SELECT name FROM t WHERE id = :id", qp, 1, &buf, &buf_len);
```

The parameter name must be valid UTF-8 and match the `:name` placeholder in the SQL (without the `:` prefix). Names with invalid UTF-8 or zero length are silently skipped.

Text and JSON parameters do not need to be null-terminated. The `len` field specifies the byte length. Both must be valid UTF-8.

JSON parameters are validated with a full parse. Malformed JSON (including empty strings) fails the call, as text that is not valid UTF-8 does.

BLOB parameters must be packed little-endian f32 data. The byte length must be a multiple of 4. Non-conforming payloads are treated as NULL.

## Error Handling

Each handle type has its own error message function. The error message is valid until the next API call on the same handle.

```c
/* Database handle errors */
if (stoolap_exec(db, "INVALID SQL", NULL) != STOOLAP_OK) {
    fprintf(stderr, "Error: %s\n", stoolap_errmsg(db));
}

/* Statement handle errors */
if (stoolap_stmt_exec(stmt, params, len, NULL) != STOOLAP_OK) {
    fprintf(stderr, "Error: %s\n", stoolap_stmt_errmsg(stmt));
}

/* Transaction handle errors (before commit/rollback) */
if (stoolap_tx_exec(tx, sql, NULL) != STOOLAP_OK) {
    fprintf(stderr, "Error: %s\n", stoolap_tx_errmsg(tx));
}

/* Global error (for stoolap_open failures, or after commit/rollback) */
if (stoolap_open("bad://dsn", &db) != STOOLAP_OK) {
    fprintf(stderr, "Error: %s\n", stoolap_errmsg(NULL));
}
```

| Function | Use when |
|----------|----------|
| `stoolap_errmsg(db)` | After `stoolap_exec*`, `stoolap_query*` (including `stoolap_query_params_all` and `stoolap_query_named_all`), `stoolap_prepare`, `stoolap_stmt_exec_batch` fail |
| `stoolap_errmsg(NULL)` | After `stoolap_open*` fails, or after `stoolap_tx_commit`/`stoolap_tx_rollback` fails |
| `stoolap_stmt_errmsg(stmt)` | After `stoolap_stmt_exec*`, `stoolap_stmt_query*` (including the `_all` forms, even when run inside a transaction) fail |
| `stoolap_tx_errmsg(tx)` | After `stoolap_tx_exec*`, `stoolap_tx_query*`, `stoolap_tx_stmt_*` fail |
| `stoolap_rows_errmsg(rows)` | After `stoolap_rows_next`, `stoolap_rows_fetch_all` or `stoolap_rows_fetch_chunk` returns `STOOLAP_ERROR` |

If no error has occurred, all `*_errmsg()` functions return an empty string (`""`), never NULL.

### Error Kinds and Retrying

Branch on the kind of an error, not on its message: messages may be reworded between releases, kinds do not change. Each `*_errmsg()` function has two siblings that take the same handle (NULL included):

- `*_errkind()` returns the kind as one snake_case word, the same name the Rust API's `Error::kind()` and the CLI's agent mode give: for example `write_conflict`, `unique_constraint`, `primary_key_constraint`, `not_null_constraint`, `parse`, `table_or_view_not_found`, `query_cancelled`. A bad argument the C API refuses itself (a NULL pointer, invalid UTF-8, `max_rows` below 1) is `invalid_argument`; a call on a transaction already ended is `transaction_ended`; a panic the C API caught is `internal` (see below). With no error it returns `""`.
- `*_errretryable()` returns 1 when the statement that failed may succeed if run again (another transaction's write was in the way, or the transaction's view was overtaken), 0 otherwise. When a failed `stoolap_tx_commit()` gives 1, run the whole transaction again from a new begin. Do not run it again on any other commit failure: with `wal_outcome_unknown` the log write failed and could not be cut back, so the transaction's outcome is unknown and the next open may still replay it.

The C API catches a panic only in a library built with `panic = "unwind"`, Rust's default and the dev profile's. The call then returns `STOOLAP_ERROR`, and a call that writes an error record writes the panic there as `internal`. `stoolap_close()` writes none: it frees the handle that holds the record. A library built with `panic = "abort"` (this repository's release profile sets it), and every `wasm32-wasip1` build, ends at a panic: the process aborts or the module traps in the call, which never returns a code, and no `*_errmsg()` records it.

```c
for (int attempt = 0; attempt < 5; attempt++) {
    StoolapTx* tx = NULL;
    if (stoolap_begin(db, &tx) != STOOLAP_OK) break;
    if (stoolap_tx_exec(tx, "UPDATE accounts SET balance = balance - 10 WHERE id = 1", NULL) != STOOLAP_OK) {
        int retry = stoolap_tx_errretryable(tx);
        fprintf(stderr, "%s: %s\n", stoolap_tx_errkind(tx), stoolap_tx_errmsg(tx));
        stoolap_tx_rollback(tx);
        if (retry) continue;
        break;
    }
    if (stoolap_tx_commit(tx) == STOOLAP_OK) break;
    /* The handle is gone: the commit's error is in the global slot */
    if (!stoolap_errretryable(NULL)) {
        fprintf(stderr, "%s: %s\n", stoolap_errkind(NULL), stoolap_errmsg(NULL));
        break;
    }
}
```

## Thread Safety

A single `StoolapDB` handle must not be used from multiple threads simultaneously. For multi-threaded use, clone the handle with `stoolap_clone()`. Each clone shares the underlying engine (data, indexes, transactions) but has its own executor and error state.

```c
StoolapDB* db = NULL;
stoolap_open("memory://shared", &db);

stoolap_exec(db, "CREATE TABLE t (id INTEGER PRIMARY KEY, val TEXT)", NULL);

/* Clone for each worker thread */
StoolapDB* thread_db = NULL;
stoolap_clone(db, &thread_db);

/* Pass thread_db to the worker thread */
/* ... use thread_db exclusively in that thread ... */

/* Each clone must be closed independently */
stoolap_close(thread_db);
stoolap_close(db);
```

### Thread Safety Rules

- **StoolapDB**: Do not share across threads. Use `stoolap_clone()` for per-thread handles.
- **StoolapStmt**: Do not use concurrently from multiple threads.
- **StoolapTx**: Must remain on the thread that created it.
- **StoolapRows**: Must remain on the thread that created it.

## Type Mapping

| SQL Type | Type Constant | C Accessor | C Type |
|----------|:-------------:|------------|--------|
| `NULL` | `STOOLAP_TYPE_NULL` | `stoolap_rows_column_is_null()` | `int32_t` (1 or 0) |
| `INTEGER` | `STOOLAP_TYPE_INTEGER` | `stoolap_rows_column_int64()` | `int64_t` |
| `FLOAT` / `REAL` | `STOOLAP_TYPE_FLOAT` | `stoolap_rows_column_double()` | `double` |
| `TEXT` | `STOOLAP_TYPE_TEXT` | `stoolap_rows_column_text()` | `const char*` |
| `BOOLEAN` | `STOOLAP_TYPE_BOOLEAN` | `stoolap_rows_column_bool()` | `int32_t` (1 or 0) |
| `TIMESTAMP` | `STOOLAP_TYPE_TIMESTAMP` | `stoolap_rows_column_timestamp()` | `int64_t` (nanos since epoch) |
| `JSON` | `STOOLAP_TYPE_JSON` | `stoolap_rows_column_text()` | `const char*` (JSON string) |
| `VECTOR` | `STOOLAP_TYPE_BLOB` | `stoolap_rows_column_blob()` | `const uint8_t*` (packed little-endian f32) |

Any column can also be read as text via `stoolap_rows_column_text()`, which performs type coercion (integers, floats, booleans, timestamps, and vectors are converted to their string representation).

A TIMESTAMP holds years 0000 to 9999, but nanoseconds since the epoch in an `int64_t` hold only `1677-09-21 00:12:43.145224192` to `2262-04-11 23:47:16.854775807` UTC. A TIMESTAMP outside that range is handed out as a wide cell: `stoolap_rows_column_type()` gives `STOOLAP_TYPE_TIMESTAMP_WIDE`, `stoolap_rows_column_timestamp_wide()` gives its seconds since the epoch and the nanoseconds past that second, `stoolap_rows_column_timestamp()` gives 0, and the packed format writes it with tag 8 as an `int64` of seconds and a `uint32` of nanoseconds. `stoolap_rows_column_timestamp_wide()` reads a TIMESTAMP inside the range too. To pass such a time as a parameter, set `value_type` to `STOOLAP_TYPE_TIMESTAMP_WIDE` and fill `timestamp_wide`; it takes any time in years 0000 to 9999, and a time outside those years or nanoseconds outside 0 to 999999999 are an error.

`stoolap_rows_column_blob()` only returns data for VECTOR columns. For JSON and other extension types it returns NULL. The returned bytes are the raw packed f32 payload without any internal headers.

**Interior NUL bytes**: `stoolap_rows_column_text()` always sets `out_len` to the full byte length of the value, which may exceed `strlen()` if the text contains embedded `\0` bytes. Callers using `out_len` can access the complete data. Callers treating the pointer as a C string will see a truncated view at the first `\0`.

## Memory Management

The C API is designed so that callers never need to free individual strings. All returned `const char*` pointers are managed by their parent handle and become invalid when the handle is closed or the next row is fetched.

`stoolap_string_free()` is provided for future use. Currently, no public API function returns a string that requires explicit freeing.

**Summary of rules:**

- Never free pointers returned by `stoolap_errmsg()`, `stoolap_rows_column_text()`, `stoolap_rows_column_name()`, `stoolap_stmt_sql()`, or `stoolap_version()`.
- Never free buffers from `stoolap_rows_fetch_chunk()` or the `*_query*_all()` functions: their handle owns and reuses them. Only `stoolap_rows_fetch_all()` buffers are freed, with `stoolap_buffer_free()`.
- Always call `stoolap_rows_close()` on every `StoolapRows` handle, even after `STOOLAP_DONE`.
- Always call `stoolap_stmt_finalize()` on every `StoolapStmt` handle.
- Always call `stoolap_close()` on every `StoolapDB` handle.
- Transaction handles are freed by `stoolap_tx_commit()` or `stoolap_tx_rollback()`.

## Bulk Fetch

`stoolap_rows_fetch_all()` consumes all remaining rows from a result set into a single packed binary buffer. This is useful for language bindings that need to transfer entire result sets across the FFI boundary in one call, avoiding per-row overhead.

```c
StoolapRows* rows = NULL;
stoolap_query(db, "SELECT id, name, age FROM users", &rows);

uint8_t* buf = NULL;
int64_t buf_len = 0;
if (stoolap_rows_fetch_all(rows, &buf, &buf_len) == STOOLAP_OK) {
    /* Parse the binary buffer (see format below) */
    /* ... */
    stoolap_buffer_free(buf, buf_len);
}
stoolap_rows_close(rows);
```

### Binary Format

The buffer layout is:

```
[column_count: u32 LE]
[for each column: name_len:u16 LE, name_bytes:u8[name_len]]
[row_count: u32 LE]
[for each row, for each column:
  type_tag: u8
  payload:
    NULL(0):      (empty)
    INTEGER(1):   i64 LE (8 bytes)
    FLOAT(2):     f64 LE (8 bytes)
    TEXT(3):      len:u32 LE + bytes
    BOOLEAN(4):   u8 (0 or 1)
    TIMESTAMP(5): i64 LE (8 bytes, nanos since epoch)
    JSON(6):      len:u32 LE + bytes
    BLOB(7):      len:u32 LE + bytes (packed f32 for vectors)
    TIMESTAMP_WIDE(8): seconds:i64 LE + nanos:u32 LE (12 bytes)
]
```

The caller must free the buffer with `stoolap_buffer_free(buf, buf_len)`. The rows handle must still be closed with `stoolap_rows_close()` after the fetch.

If the query fails while its rows are being produced (for example a parameterized `REGEXP` with an invalid pattern), `stoolap_rows_fetch_all()` returns `STOOLAP_ERROR`, sets no buffer, and the message is available from `stoolap_rows_errmsg()`. A result is never returned cut short.

A column name longer than 65,535 bytes, which `name_len` cannot say, is an error in the same way, for every call that returns this format (`stoolap_rows_fetch_all()`, `stoolap_rows_fetch_chunk()`, `stoolap_query_params_all()`, `stoolap_query_named_all()` and `stoolap_stmt_query_all()`). A column named after a long expression gets such a name; give it an alias. Reading the rows one by one with `stoolap_rows_next()` and `stoolap_rows_column_name()` is not limited.

### Chunked Fetch

`stoolap_rows_fetch_chunk()` packs at most `max_rows` of the remaining rows in the same format and advances the cursor. A binding can serve its own row iterator from the chunk and cross the FFI boundary once per chunk instead of once per row and column. Every chunk carries the column header; `out_rows` is 0 once the result is exhausted.

The chunk buffer belongs to the rows handle and is reused for the next chunk, so there is nothing to free and no allocation per chunk once the buffer has grown. Read or copy a chunk before the next call on the same handle.

```c
StoolapRows* rows = NULL;
stoolap_query(db, "SELECT id, name FROM users", &rows);

const uint8_t* buf = NULL;
int64_t buf_len = 0;
int32_t n = 0;
while (stoolap_rows_fetch_chunk(rows, 256, &buf, &buf_len, &n) == STOOLAP_OK && n > 0) {
    /* Parse n rows from buf (format above) before the next call */
}
stoolap_rows_close(rows);
```

`stoolap_rows_fetch_chunk()` and `stoolap_rows_next()` advance the same cursor and can be mixed.

### Query and Fetch in One Call

`stoolap_stmt_query_all()` and `stoolap_query_params_all()` run a query and return all of its rows in the packed format in a single call. No rows handle is created, so a point lookup is one FFI call instead of four (query, fetch, free, close). Pass a transaction handle as `tx` to run inside it, or NULL to run outside a transaction. For `stoolap_query_params_all()` and `stoolap_query_named_all()`, `tx` must be begun on the same database as `db`, or on a `stoolap_clone()` of it; a transaction from another database returns `STOOLAP_ERROR`. `stoolap_stmt_query_named_all()` and `stoolap_query_named_all()` are the same calls with named parameters.

The buffer belongs to the statement (`stoolap_stmt_query_all`, `stoolap_stmt_query_named_all`) or the database handle (`stoolap_query_params_all`, `stoolap_query_named_all`) and is reused by the next call on that handle, so it must not be freed and must be read before that call. A buffer that grew beyond 1 MiB for a large result is released at the next call. Errors are read with `stoolap_stmt_errmsg(stmt)` or `stoolap_errmsg(db)`, including when the call ran inside `tx`.

```c
StoolapStmt* stmt = NULL;
stoolap_prepare(db, "SELECT name FROM users WHERE id = $1", &stmt);

StoolapValue id = { .value_type = STOOLAP_TYPE_INTEGER, .v.integer = 42 };
const uint8_t* buf = NULL;
int64_t buf_len = 0;
if (stoolap_stmt_query_all(stmt, NULL, &id, 1, &buf, &buf_len) == STOOLAP_OK) {
    /* Parse buf before the next call on stmt */
} else {
    fprintf(stderr, "%s\n", stoolap_stmt_errmsg(stmt));
}

/* Ad-hoc SQL inside a transaction */
StoolapTx* tx = NULL;
stoolap_begin(db, &tx);
if (stoolap_query_params_all(db, tx, "SELECT COUNT(*) FROM users", NULL, 0, &buf, &buf_len) != STOOLAP_OK) {
    fprintf(stderr, "%s\n", stoolap_errmsg(db));
}
stoolap_tx_commit(tx);
```

## API Reference

### Library

| Function | Returns | Description |
|----------|---------|-------------|
| `stoolap_version()` | `const char*` | Version string (static, never free) |

### Database Lifecycle

| Function | Returns | Description |
|----------|---------|-------------|
| `stoolap_open(dsn, &db)` | `int32_t` | Open by DSN string |
| `stoolap_open_in_memory(&db)` | `int32_t` | Open a unique in-memory database |
| `stoolap_clone(db, &out_db)` | `int32_t` | Clone handle for multi-threaded use |
| `stoolap_close(db)` | `int32_t` | Close and free (NULL-safe) |
| `stoolap_errmsg(db)` | `const char*` | Last error (pass NULL for global error) |
| `stoolap_errkind(db)` | `const char*` | Kind of the last error (pass NULL for global error) |
| `stoolap_errretryable(db)` | `int32_t` | 1 if the last error is retryable (pass NULL for global error) |

### Execute (DDL/DML)

| Function | Returns | Description |
|----------|---------|-------------|
| `stoolap_exec(db, sql, &affected)` | `int32_t` | Execute without parameters |
| `stoolap_exec_params(db, sql, params, len, &affected)` | `int32_t` | Execute with positional parameters |
| `stoolap_exec_params_counts(db, sql, params, len, &affected, &changed)` | `int32_t` | Execute with positional parameters, also reporting the rows an UPDATE changed |
| `stoolap_exec_named(db, sql, params, len, &affected)` | `int32_t` | Execute with named parameters |

### Query

| Function | Returns | Description |
|----------|---------|-------------|
| `stoolap_query(db, sql, &rows)` | `int32_t` | Query without parameters |
| `stoolap_query_params(db, sql, params, len, &rows)` | `int32_t` | Query with positional parameters |
| `stoolap_query_named(db, sql, params, len, &rows)` | `int32_t` | Query with named parameters |

### Prepared Statements

| Function | Returns | Description |
|----------|---------|-------------|
| `stoolap_prepare(db, sql, &stmt)` | `int32_t` | Prepare a SQL statement |
| `stoolap_stmt_exec(stmt, params, len, &affected)` | `int32_t` | Execute prepared statement |
| `stoolap_stmt_exec_counts(stmt, params, len, &affected, &changed)` | `int32_t` | Execute prepared statement, also reporting the rows an UPDATE changed |
| `stoolap_stmt_exec_batch(db, stmt, params, params_per_row, row_count, &total)` | `int32_t` | Execute batch in a single transaction |
| `stoolap_stmt_query(stmt, params, len, &rows)` | `int32_t` | Query with prepared statement |
| `stoolap_stmt_exec_named(stmt, params, len, &affected)` | `int32_t` | Execute prepared statement with named parameters |
| `stoolap_stmt_query_named(stmt, params, len, &rows)` | `int32_t` | Query with prepared statement and named parameters |
| `stoolap_stmt_sql(stmt)` | `const char*` | Get SQL text (valid until finalize) |
| `stoolap_stmt_finalize(stmt)` | `void` | Destroy statement (NULL-safe) |
| `stoolap_stmt_errmsg(stmt)` | `const char*` | Last error message |
| `stoolap_stmt_errkind(stmt)` | `const char*` | Kind of the last error |
| `stoolap_stmt_errretryable(stmt)` | `int32_t` | 1 if the last error is retryable |

### Transactions

| Function | Returns | Description |
|----------|---------|-------------|
| `stoolap_begin(db, &tx)` | `int32_t` | Begin with READ COMMITTED |
| `stoolap_begin_with_isolation(db, level, &tx)` | `int32_t` | Begin with specific isolation level |
| `stoolap_tx_exec(tx, sql, &affected)` | `int32_t` | Execute in transaction |
| `stoolap_tx_exec_params(tx, sql, params, len, &affected)` | `int32_t` | Execute with positional parameters in transaction |
| `stoolap_tx_exec_params_counts(tx, sql, params, len, &affected, &changed)` | `int32_t` | Execute with positional parameters in transaction, also reporting the rows an UPDATE changed |
| `stoolap_tx_exec_named(tx, sql, params, len, &affected)` | `int32_t` | Execute with named parameters in transaction |
| `stoolap_tx_query(tx, sql, &rows)` | `int32_t` | Query in transaction |
| `stoolap_tx_query_params(tx, sql, params, len, &rows)` | `int32_t` | Query with positional parameters in transaction |
| `stoolap_tx_query_named(tx, sql, params, len, &rows)` | `int32_t` | Query with named parameters in transaction |
| `stoolap_tx_stmt_exec(tx, stmt, params, len, &affected)` | `int32_t` | Execute prepared statement in transaction |
| `stoolap_tx_stmt_exec_named(tx, stmt, params, len, &affected)` | `int32_t` | Execute prepared statement with named params in transaction |
| `stoolap_tx_stmt_query(tx, stmt, params, len, &rows)` | `int32_t` | Query with prepared statement in transaction |
| `stoolap_tx_stmt_query_named(tx, stmt, params, len, &rows)` | `int32_t` | Query with prepared statement and named params in transaction |
| `stoolap_tx_commit(tx)` | `int32_t` | Commit and free handle |
| `stoolap_tx_rollback(tx)` | `int32_t` | Rollback and free handle |
| `stoolap_tx_errmsg(tx)` | `const char*` | Last error message |
| `stoolap_tx_errkind(tx)` | `const char*` | Kind of the last error |
| `stoolap_tx_errretryable(tx)` | `int32_t` | 1 if the last error is retryable |

### Result Set

| Function | Returns | Description |
|----------|---------|-------------|
| `stoolap_rows_next(rows)` | `int32_t` | Advance to next row (`STOOLAP_ROW`, `STOOLAP_DONE`, or `STOOLAP_ERROR`) |
| `stoolap_rows_column_count(rows)` | `int32_t` | Number of columns |
| `stoolap_rows_column_name(rows, i)` | `const char*` | Column name by index (NULL if out of bounds) |
| `stoolap_rows_column_type(rows, i)` | `int32_t` | Column type (`STOOLAP_TYPE_*`) in current row |
| `stoolap_rows_column_int64(rows, i)` | `int64_t` | Integer value (0 if NULL) |
| `stoolap_rows_column_double(rows, i)` | `double` | Float value (0.0 if NULL) |
| `stoolap_rows_column_text(rows, i, &len)` | `const char*` | Text value (NULL if NULL column) |
| `stoolap_rows_column_bool(rows, i)` | `int32_t` | Boolean value (0 if NULL) |
| `stoolap_rows_column_timestamp(rows, i)` | `int64_t` | Nanoseconds since epoch (0 if NULL) |
| `stoolap_rows_column_timestamp_wide(rows, i, &secs, &nanos)` | `int32_t` | Seconds since epoch and nanoseconds, for any TIMESTAMP (`STOOLAP_ERROR` if NULL) |
| `stoolap_rows_column_blob(rows, i, &len)` | `const uint8_t*` | Vector payload as packed f32 (NULL if not VECTOR) |
| `stoolap_rows_column_is_null(rows, i)` | `int32_t` | 1 if NULL, 0 otherwise |
| `stoolap_rows_affected(rows)` | `int64_t` | Rows affected (for DML results) |
| `stoolap_rows_close(rows)` | `void` | Close and free (NULL-safe, must always be called) |
| `stoolap_rows_errmsg(rows)` | `const char*` | Last error message |
| `stoolap_rows_errkind(rows)` | `const char*` | Kind of the last error |
| `stoolap_rows_errretryable(rows)` | `int32_t` | 1 if the last error is retryable |

### Bulk Fetch

| Function | Returns | Description |
|----------|---------|-------------|
| `stoolap_rows_fetch_all(rows, &buf, &len)` | `int32_t` | Fetch all remaining rows into a packed binary buffer |
| `stoolap_buffer_free(buf, len)` | `void` | Free a buffer from `stoolap_rows_fetch_all` (NULL-safe) |
| `stoolap_rows_fetch_chunk(rows, max, &buf, &len, &n)` | `int32_t` | Fetch up to `max` rows into a buffer owned by the rows handle; `n == 0` at the end |
| `stoolap_stmt_query_all(stmt, tx, params, len, &buf, &buf_len)` | `int32_t` | Run a prepared statement and pack all rows into a buffer owned by the statement |
| `stoolap_stmt_query_named_all(stmt, tx, params, len, &buf, &buf_len)` | `int32_t` | `stoolap_stmt_query_all` with named parameters |
| `stoolap_query_params_all(db, tx, sql, params, len, &buf, &buf_len)` | `int32_t` | Run SQL and pack all rows into a buffer owned by the database handle |
| `stoolap_query_named_all(db, tx, sql, params, len, &buf, &buf_len)` | `int32_t` | `stoolap_query_params_all` with named parameters |

### Memory

| Function | Returns | Description |
|----------|---------|-------------|
| `stoolap_string_free(s)` | `void` | Free a library-allocated string (NULL-safe). Reserved for future use. |
