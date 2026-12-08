/*
 * Copyright 2025 Stoolap Contributors
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/**
 * @file stoolap.h
 * @brief Stoolap C API: high-performance embedded SQL database.
 *
 * C interface with opaque handles, step-based result iteration,
 * and per-handle error messages.
 *
 * Build: cargo build --release --features ffi
 * Link:  -lstoolap (libstoolap.so / libstoolap.dylib / stoolap.dll)
 */

#ifndef STOOLAP_H
#define STOOLAP_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Opaque handles
 * ========================================================================= */

/** Database connection handle. */
typedef struct StoolapDB     StoolapDB;

/** Prepared statement handle. */
typedef struct StoolapStmt   StoolapStmt;

/** Transaction handle. */
typedef struct StoolapTx     StoolapTx;

/** Result set iterator handle. */
typedef struct StoolapRows   StoolapRows;

/* =========================================================================
 * Status codes
 * ========================================================================= */

/** Operation succeeded. */
#define STOOLAP_OK      0

/** Operation failed. Call the appropriate *_errmsg() for details. */
#define STOOLAP_ERROR   1

/** stoolap_rows_next(): a row is available. */
#define STOOLAP_ROW     100

/** stoolap_rows_next(): no more rows. */
#define STOOLAP_DONE    101

/* =========================================================================
 * Value type codes
 * ========================================================================= */

#define STOOLAP_TYPE_NULL       0
#define STOOLAP_TYPE_INTEGER    1
#define STOOLAP_TYPE_FLOAT      2
#define STOOLAP_TYPE_TEXT       3
#define STOOLAP_TYPE_BOOLEAN    4
#define STOOLAP_TYPE_TIMESTAMP  5
#define STOOLAP_TYPE_JSON       6
#define STOOLAP_TYPE_BLOB       7
/** A TIMESTAMP as seconds and nanoseconds since the epoch: any time as a
 *  parameter, and the cell of a time an int64 of nanoseconds cannot hold. */
#define STOOLAP_TYPE_TIMESTAMP_WIDE 8

/* =========================================================================
 * Isolation levels
 * ========================================================================= */

#define STOOLAP_ISOLATION_READ_COMMITTED    0
#define STOOLAP_ISOLATION_SNAPSHOT          1

/* =========================================================================
 * Parameter value struct
 * ========================================================================= */

/** Tagged union for passing parameter values to SQL statements. */
typedef struct StoolapValue {
    /** One of STOOLAP_TYPE_* constants. */
    int32_t value_type;
    int32_t _padding;
    union {
        int64_t  integer;
        double   float64;
        int32_t  boolean;
        struct { const char*    ptr; int64_t len; } text;   /**< STOOLAP_TYPE_TEXT / _JSON */
        struct { const uint8_t* ptr; int64_t len; } blob;  /**< STOOLAP_TYPE_BLOB: packed f32, len must be multiple of 4 */
        /** Nanoseconds since Unix epoch (UTC). */
        int64_t  timestamp_nanos;
        /** STOOLAP_TYPE_TIMESTAMP_WIDE: seconds since Unix epoch (UTC) and the
         *  nanoseconds past that second, 0 to 999999999. */
        struct { int64_t seconds; int32_t nanos; } timestamp_wide;
    } v;
} StoolapValue;

/** A named parameter for :name-style bindings. */
typedef struct StoolapNamedParam {
    /** Parameter name without the ':' prefix. Need not be null-terminated. */
    const char* name;
    /** Length of name in bytes. */
    int32_t name_len;
    int32_t _padding;
    /** Parameter value. */
    StoolapValue value;
} StoolapNamedParam;

/* =========================================================================
 * Library info
 * ========================================================================= */

/**
 * Returns the stoolap version string (e.g. "0.5.0").
 * The returned pointer is static and must NOT be freed.
 */
const char* stoolap_version(void);

/* =========================================================================
 * Thread safety
 * =========================================================================
 *
 * A single StoolapDB handle must NOT be used concurrently from multiple
 * threads. To use stoolap from multiple threads, clone the handle with
 * stoolap_clone(). Each clone shares the underlying engine (data, indexes,
 * transactions) but has its own executor and error state.
 *
 * StoolapRows and StoolapTx handles must remain on the thread that created
 * them. StoolapStmt handles must not be used concurrently.
 *
 * Recommended pattern:
 *   StoolapDB* db;
 *   stoolap_open("file:///path/to/db", &db);
 *
 *   // Per worker thread:
 *   StoolapDB* thread_db;
 *   stoolap_clone(db, &thread_db);
 *   // ... use thread_db exclusively in this thread ...
 *   stoolap_close(thread_db);
 *
 *   stoolap_close(db);
 */

/* =========================================================================
 * Database lifecycle
 * ========================================================================= */

/**
 * Open a database connection.
 *
 * @param dsn     DSN string. Supported schemes:
 *                  "memory://"           - in-memory database
 *                  "file:///path/to/db"  - persistent database
 *                File DSN supports query parameters:
 *                  sync_mode=none|normal|full
 *                  compression=on|off
 *                  wal_flush_trigger=<bytes>
 *                  checkpoint_interval=<seconds>
 *                Example: "file:///tmp/mydb?sync_mode=full&compression=on"
 * @param out_db  On success, receives the database handle.
 * @return STOOLAP_OK on success. On failure, *out_db is NULL.
 *         Use stoolap_errmsg(NULL) to get the error message.
 */
int32_t stoolap_open(const char* dsn, StoolapDB** out_db);

/**
 * Open a new in-memory database.
 * Each call creates a unique, isolated instance.
 */
int32_t stoolap_open_in_memory(StoolapDB** out_db);

/**
 * Clone a database handle for multi-threaded use.
 *
 * The new handle shares the same underlying engine but has its own
 * executor and error state. Each clone must be closed independently.
 *
 * @param db      Source database handle.
 * @param out_db  On success, receives the cloned handle.
 */
int32_t stoolap_clone(const StoolapDB* db, StoolapDB** out_db);

/**
 * Close a database connection and free all associated resources.
 * Safe to call with NULL (no-op).
 * After this call, the db pointer is invalid.
 */
int32_t stoolap_close(StoolapDB* db);

/**
 * Get the last error message for a database handle.
 *
 * @param db  Database handle, or NULL for the last global error
 *            (e.g. from stoolap_open failures).
 * @return Pointer valid until the next API call on this handle.
 *         Returns "" if no error. Must NOT be freed.
 */
const char* stoolap_errmsg(const StoolapDB* db);

/**
 * Get the kind of the last error for a database handle: one stable
 * snake_case word, the name the Rust API's Error::kind() gives, such as
 * "write_conflict", "unique_constraint", "parse" or "invalid_argument".
 * Branch on it instead of on the message text, which may be reworded.
 *
 * @param db  Database handle, or NULL for the last global error
 *            (from stoolap_open, stoolap_tx_commit and stoolap_tx_rollback
 *            failures).
 * @return Pointer valid until the next API call on this handle.
 *         Returns "" if no error. Must NOT be freed.
 */
const char* stoolap_errkind(const StoolapDB* db);

/**
 * Whether the statement that failed with the last error may succeed when
 * run again (the Rust API's Error::is_retryable()): another transaction's
 * write was in the way, or the transaction's view was overtaken. When a
 * failed commit gives 1, run the whole transaction again from a new begin.
 * Never on a commit failure that gives 0: after "wal_outcome_unknown" the
 * transaction's outcome is unknown and the next open may still replay it.
 *
 * @param db  Database handle, or NULL for the last global error.
 * @return 1 if retryable, 0 if not or if there is no error.
 */
int32_t stoolap_errretryable(const StoolapDB* db);

/* =========================================================================
 * Execute (DDL/DML)
 * ========================================================================= */

/**
 * Execute a SQL statement without parameters.
 *
 * @param rows_affected  If non-NULL, receives the number of affected rows.
 */
int32_t stoolap_exec(StoolapDB* db, const char* sql, int64_t* rows_affected);

/**
 * Execute a SQL statement with positional parameters ($1, $2, ...).
 *
 * @param params      Array of parameter values. May be NULL if params_len is 0.
 * @param params_len  Number of parameters.
 * @param rows_affected  If non-NULL, receives the number of affected rows.
 */
int32_t stoolap_exec_params(
    StoolapDB* db,
    const char* sql,
    const StoolapValue* params,
    int32_t params_len,
    int64_t* rows_affected
);

/**
 * Execute a SQL statement with positional parameters, reporting two counts.
 *
 * @param rows_affected  If non-NULL, receives the rows the statement matched.
 * @param rows_changed   If non-NULL, receives, for an UPDATE, the matched rows
 *                       whose SET changed a value; for any other statement,
 *                       the rows affected. A statement with RETURNING
 *                       reports both counts as 0.
 */
int32_t stoolap_exec_params_counts(
    StoolapDB* db,
    const char* sql,
    const StoolapValue* params,
    int32_t params_len,
    int64_t* rows_affected,
    int64_t* rows_changed
);

/**
 * Execute a SQL statement with named parameters (:name).
 *
 * @param params      Array of named parameters. May be NULL if params_len is 0.
 * @param params_len  Number of parameters.
 * @param rows_affected  If non-NULL, receives the number of affected rows.
 */
int32_t stoolap_exec_named(
    StoolapDB* db,
    const char* sql,
    const StoolapNamedParam* params,
    int32_t params_len,
    int64_t* rows_affected
);

/* =========================================================================
 * Query (returns result rows)
 * ========================================================================= */

/**
 * Execute a query without parameters.
 * On success, *out_rows must be closed with stoolap_rows_close().
 */
int32_t stoolap_query(StoolapDB* db, const char* sql, StoolapRows** out_rows);

/**
 * Execute a query with positional parameters.
 * On success, *out_rows must be closed with stoolap_rows_close().
 */
int32_t stoolap_query_params(
    StoolapDB* db,
    const char* sql,
    const StoolapValue* params,
    int32_t params_len,
    StoolapRows** out_rows
);

/**
 * Execute a query with named parameters (:name).
 * On success, *out_rows must be closed with stoolap_rows_close().
 */
int32_t stoolap_query_named(
    StoolapDB* db,
    const char* sql,
    const StoolapNamedParam* params,
    int32_t params_len,
    StoolapRows** out_rows
);

/* =========================================================================
 * Prepared statements
 * ========================================================================= */

/**
 * Prepare a SQL statement for repeated execution.
 * On success, *out_stmt must be finalized with stoolap_stmt_finalize().
 *
 * The statement keeps the underlying database engine alive even if the
 * originating StoolapDB handle is closed before the statement is finalized.
 */
int32_t stoolap_prepare(StoolapDB* db, const char* sql, StoolapStmt** out_stmt);

/**
 * Execute a prepared statement with parameters.
 */
int32_t stoolap_stmt_exec(
    StoolapStmt* stmt,
    const StoolapValue* params,
    int32_t params_len,
    int64_t* rows_affected
);

/**
 * Execute a prepared statement with parameters, reporting two counts:
 * the rows matched, and for an UPDATE the matched rows whose SET changed a
 * value (the rows affected for any other statement, 0 for one with
 * RETURNING). Either may be NULL.
 */
int32_t stoolap_stmt_exec_counts(
    StoolapStmt* stmt,
    const StoolapValue* params,
    int32_t params_len,
    int64_t* rows_affected,
    int64_t* rows_changed
);

/**
 * Execute a prepared statement as a batch inside a single transaction.
 *
 * @param db             Database handle (used to begin the transaction).
 * @param stmt           Prepared statement to execute for each row.
 * @param params         Flat row-major array of row_count * params_per_row values.
 * @param params_per_row Number of parameters per row.
 * @param row_count      Number of rows to execute.
 * @param total_affected On success, receives the total rows affected.
 * @return STOOLAP_OK on success. On an error before the commit the
 *         transaction is rolled back. If the commit fails with
 *         "wal_outcome_unknown" the outcome is unknown and the next open
 *         may still replay it: do not run the batch again.
 */
int32_t stoolap_stmt_exec_batch(
    StoolapDB* db,
    const StoolapStmt* stmt,
    const StoolapValue* params,
    int32_t params_per_row,
    int32_t row_count,
    int64_t* total_affected
);

/**
 * Query using a prepared statement with parameters.
 * On success, *out_rows must be closed with stoolap_rows_close().
 */
int32_t stoolap_stmt_query(
    StoolapStmt* stmt,
    const StoolapValue* params,
    int32_t params_len,
    StoolapRows** out_rows
);

/**
 * Execute a prepared statement with named parameters (:name).
 */
int32_t stoolap_stmt_exec_named(
    StoolapStmt* stmt,
    const StoolapNamedParam* params,
    int32_t params_len,
    int64_t* rows_affected
);

/**
 * Query using a prepared statement with named parameters (:name).
 * On success, *out_rows must be closed with stoolap_rows_close().
 */
int32_t stoolap_stmt_query_named(
    StoolapStmt* stmt,
    const StoolapNamedParam* params,
    int32_t params_len,
    StoolapRows** out_rows
);

/**
 * Get the SQL text of a prepared statement.
 * Returns a pointer valid for the lifetime of the statement. Must NOT be freed.
 */
const char* stoolap_stmt_sql(const StoolapStmt* stmt);

/**
 * Finalize (destroy) a prepared statement and free resources.
 * Safe to call with NULL (no-op).
 */
void stoolap_stmt_finalize(StoolapStmt* stmt);

/** Get the last error message for a statement handle. */
const char* stoolap_stmt_errmsg(const StoolapStmt* stmt);

/** Get the kind of the last error for a statement handle (see stoolap_errkind). */
const char* stoolap_stmt_errkind(const StoolapStmt* stmt);

/** Whether the last error for a statement handle is retryable (see stoolap_errretryable). */
int32_t stoolap_stmt_errretryable(const StoolapStmt* stmt);

/* =========================================================================
 * Transactions
 * ========================================================================= */

/**
 * Begin a transaction with the default isolation level (READ COMMITTED).
 * The transaction must be ended with stoolap_tx_commit() or stoolap_tx_rollback().
 *
 * The transaction keeps the underlying database engine alive even if the
 * originating StoolapDB handle is closed before the transaction ends.
 */
int32_t stoolap_begin(StoolapDB* db, StoolapTx** out_tx);

/**
 * Begin a transaction with a specific isolation level.
 * @param isolation  STOOLAP_ISOLATION_READ_COMMITTED or STOOLAP_ISOLATION_SNAPSHOT.
 */
int32_t stoolap_begin_with_isolation(
    StoolapDB* db,
    int32_t isolation,
    StoolapTx** out_tx
);

/** Execute within a transaction (no parameters). */
int32_t stoolap_tx_exec(StoolapTx* tx, const char* sql, int64_t* rows_affected);

/** Execute within a transaction (with parameters). */
int32_t stoolap_tx_exec_params(
    StoolapTx* tx,
    const char* sql,
    const StoolapValue* params,
    int32_t params_len,
    int64_t* rows_affected
);

/**
 * Execute within a transaction (with parameters), reporting the rows
 * matched and, for an UPDATE, the matched rows whose SET changed a value.
 * A statement with RETURNING reports both as 0. Either count pointer may
 * be NULL.
 */
int32_t stoolap_tx_exec_params_counts(
    StoolapTx* tx,
    const char* sql,
    const StoolapValue* params,
    int32_t params_len,
    int64_t* rows_affected,
    int64_t* rows_changed
);

/** Execute within a transaction (with named parameters). */
int32_t stoolap_tx_exec_named(
    StoolapTx* tx,
    const char* sql,
    const StoolapNamedParam* params,
    int32_t params_len,
    int64_t* rows_affected
);

/** Query within a transaction (no parameters). */
int32_t stoolap_tx_query(StoolapTx* tx, const char* sql, StoolapRows** out_rows);

/** Query within a transaction (with parameters). */
int32_t stoolap_tx_query_params(
    StoolapTx* tx,
    const char* sql,
    const StoolapValue* params,
    int32_t params_len,
    StoolapRows** out_rows
);

/** Query within a transaction (with named parameters). */
int32_t stoolap_tx_query_named(
    StoolapTx* tx,
    const char* sql,
    const StoolapNamedParam* params,
    int32_t params_len,
    StoolapRows** out_rows
);

/**
 * Execute a prepared statement within a transaction (with parameters).
 *
 * Combines parse-once performance with transaction atomicity.
 * The statement must have been created via stoolap_prepare().
 *
 * @param tx             Transaction handle.
 * @param stmt           Prepared statement handle (not consumed).
 * @param params         Array of parameter values. May be NULL if params_len is 0.
 * @param params_len     Number of parameters.
 * @param rows_affected  If non-NULL, receives the number of affected rows.
 */
int32_t stoolap_tx_stmt_exec(
    StoolapTx* tx,
    const StoolapStmt* stmt,
    const StoolapValue* params,
    int32_t params_len,
    int64_t* rows_affected
);

/**
 * Execute a prepared statement within a transaction (with named parameters).
 *
 * @param params         Array of named parameters. May be NULL if params_len is 0.
 * @param params_len     Number of parameters.
 * @param rows_affected  If non-NULL, receives the number of affected rows.
 */
int32_t stoolap_tx_stmt_exec_named(
    StoolapTx* tx,
    const StoolapStmt* stmt,
    const StoolapNamedParam* params,
    int32_t params_len,
    int64_t* rows_affected
);

/**
 * Query using a prepared statement within a transaction (with parameters).
 *
 * Combines parse-once performance with transaction atomicity.
 * On success, *out_rows must be closed with stoolap_rows_close().
 *
 * @param tx          Transaction handle.
 * @param stmt        Prepared statement handle (not consumed).
 * @param params      Array of parameter values. May be NULL if params_len is 0.
 * @param params_len  Number of parameters.
 * @param out_rows    On success, receives the result set handle.
 */
int32_t stoolap_tx_stmt_query(
    StoolapTx* tx,
    const StoolapStmt* stmt,
    const StoolapValue* params,
    int32_t params_len,
    StoolapRows** out_rows
);

/**
 * Query using a prepared statement within a transaction (with named parameters).
 *
 * @param params      Array of named parameters. May be NULL if params_len is 0.
 * @param params_len  Number of parameters.
 * @param out_rows    On success, receives the result set handle.
 */
int32_t stoolap_tx_stmt_query_named(
    StoolapTx* tx,
    const StoolapStmt* stmt,
    const StoolapNamedParam* params,
    int32_t params_len,
    StoolapRows** out_rows
);

/**
 * Commit a transaction.
 * The tx handle is consumed (freed) regardless of success or failure.
 * On failure, read the error with stoolap_errmsg(NULL), stoolap_errkind(NULL)
 * and stoolap_errretryable(NULL).
 */
int32_t stoolap_tx_commit(StoolapTx* tx);

/**
 * Rollback a transaction.
 * The tx handle is consumed (freed) regardless of success or failure.
 */
int32_t stoolap_tx_rollback(StoolapTx* tx);

/** Get the last error message for a transaction handle. */
const char* stoolap_tx_errmsg(const StoolapTx* tx);

/**
 * Get the kind of the last error for a transaction handle (see
 * stoolap_errkind). With NULL, the kind of the last global error, where a
 * failed stoolap_tx_commit or stoolap_tx_rollback leaves its error.
 */
const char* stoolap_tx_errkind(const StoolapTx* tx);

/**
 * Whether the last error for a transaction handle is retryable (see
 * stoolap_errretryable). With NULL, answers for the last global error.
 */
int32_t stoolap_tx_errretryable(const StoolapTx* tx);

/* =========================================================================
 * Result set iteration
 * ========================================================================= */

/**
 * Advance to the next row.
 * @return STOOLAP_ROW if a row is available.
 *         STOOLAP_DONE when exhausted.
 *         STOOLAP_ERROR on error (check stoolap_rows_errmsg).
 */
int32_t stoolap_rows_next(StoolapRows* rows);

/** Get the number of columns in the result set. */
int32_t stoolap_rows_column_count(const StoolapRows* rows);

/**
 * Get the name of a column by index (0-based).
 * Returns a pointer valid until stoolap_rows_close(). Must NOT be freed.
 * Returns NULL if index is out of bounds.
 */
const char* stoolap_rows_column_name(const StoolapRows* rows, int32_t index);

/**
 * Get the type of a column value in the current row.
 * Returns a STOOLAP_TYPE_* constant.
 * Only valid after a successful stoolap_rows_next().
 */
int32_t stoolap_rows_column_type(const StoolapRows* rows, int32_t index);

/** Get an integer value. Returns 0 if NULL or not convertible. */
int64_t stoolap_rows_column_int64(const StoolapRows* rows, int32_t index);

/** Get a float value. Returns 0.0 if NULL or not convertible. */
double stoolap_rows_column_double(const StoolapRows* rows, int32_t index);

/**
 * Get a text value from the current row.
 * @param out_len  If non-NULL, receives the full byte length (excluding the
 *                 trailing NUL terminator). This may exceed strlen() if the
 *                 value contains embedded NUL bytes. Use out_len to read the
 *                 complete data in that case.
 * @return Pointer valid until the next stoolap_rows_next() call.
 *         Returns NULL if the column is NULL. Must NOT be freed.
 */
const char* stoolap_rows_column_text(StoolapRows* rows, int32_t index, int64_t* out_len);

/** Get a boolean value. Returns 0 (false) if NULL or not convertible. */
int32_t stoolap_rows_column_bool(const StoolapRows* rows, int32_t index);

/**
 * Get a timestamp as nanoseconds since Unix epoch (UTC). Returns 0 if NULL.
 * A timestamp before 1677-09-21 or after 2262-04-11 has no such int64: its
 * cell is STOOLAP_TYPE_TIMESTAMP_WIDE, and this returns 0.
 */
int64_t stoolap_rows_column_timestamp(const StoolapRows* rows, int32_t index);

/**
 * Get any timestamp as seconds since Unix epoch (UTC) and the nanoseconds
 * past that second (0 to 999999999). Returns STOOLAP_OK, or STOOLAP_ERROR
 * with nothing written if the cell is NULL or not a timestamp.
 */
int32_t stoolap_rows_column_timestamp_wide(const StoolapRows* rows, int32_t index,
                                           int64_t* out_seconds, int32_t* out_nanos);

/**
 * Get a VECTOR column as packed little-endian f32 bytes.
 * Only returns data for VECTOR columns; returns NULL for JSON and other types.
 * @param out_len  Receives the byte length of the f32 payload.
 * @return Pointer valid until the next stoolap_rows_next() call.
 *         Returns NULL if not a VECTOR column or if NULL. Must NOT be freed.
 */
const uint8_t* stoolap_rows_column_blob(const StoolapRows* rows, int32_t index, int64_t* out_len);

/** Check if the current row's column is NULL. Returns 1 if NULL, 0 otherwise. */
int32_t stoolap_rows_column_is_null(const StoolapRows* rows, int32_t index);

/** Get the number of rows affected (for DML results). */
int64_t stoolap_rows_affected(const StoolapRows* rows);

/**
 * Close the result set and free resources.
 * Safe to call with NULL (no-op).
 * Must be called even after STOOLAP_DONE.
 */
void stoolap_rows_close(StoolapRows* rows);

/** Get the last error message for a rows handle. */
const char* stoolap_rows_errmsg(const StoolapRows* rows);

/** Get the kind of the last error for a rows handle (see stoolap_errkind). */
const char* stoolap_rows_errkind(const StoolapRows* rows);

/** Whether the last error for a rows handle is retryable (see stoolap_errretryable). */
int32_t stoolap_rows_errretryable(const StoolapRows* rows);

/* =========================================================================
 * Bulk fetch
 * ========================================================================= */

/**
 * Fetch all remaining rows into a packed binary buffer (single call).
 *
 * Format:
 *   [column_count: u32 LE]
 *   [for each column: name_len:u16 LE, name_bytes:u8[name_len]]
 *   [row_count: u32 LE]
 *   [for each row, for each column:
 *     type_tag: u8
 *     payload (varies):
 *       NULL(0):      (empty)
 *       INTEGER(1):   i64 LE (8 bytes)
 *       FLOAT(2):     f64 LE (8 bytes)
 *       TEXT(3):      len:u32 LE + bytes
 *       BOOLEAN(4):   u8 (0 or 1)
 *       TIMESTAMP(5): i64 LE (8 bytes, nanos since epoch)
 *       JSON(6):      len:u32 LE + bytes
 *       BLOB(7):      len:u32 LE + bytes (packed f32 for vectors)
 *       TIMESTAMP_WIDE(8): seconds:i64 LE + nanos:u32 LE (12 bytes), a
 *                     timestamp outside 1677-09-21 to 2262-04-11
 *   ]
 *
 * On success, *out_buf receives a heap-allocated buffer and *out_len its
 * byte length.  Caller MUST free with stoolap_buffer_free().
 * The rows handle's data is consumed; call stoolap_rows_close() afterward.
 * A runtime error that ends the result early returns STOOLAP_ERROR and no
 * buffer; read it with stoolap_rows_errmsg().  So does a column name of
 * more than 65535 bytes, which name_len cannot say: give it an alias.
 */
int32_t stoolap_rows_fetch_all(
    StoolapRows* rows,
    uint8_t** out_buf,
    int64_t* out_len
);

/**
 * Free a buffer allocated by stoolap_rows_fetch_all().
 * Safe to call with NULL (no-op).
 */
void stoolap_buffer_free(uint8_t* buf, int64_t len);

/**
 * Fetch up to max_rows of the remaining rows, in the stoolap_rows_fetch_all()
 * format, and advance the cursor.
 *
 * *out_rows receives the number of rows packed; 0 means the result is
 * exhausted. The buffer belongs to the rows handle: it stays valid until the
 * next call on the handle or stoolap_rows_close(), and must NOT be freed.
 */
int32_t stoolap_rows_fetch_chunk(
    StoolapRows* rows,
    int32_t max_rows,
    const uint8_t** out_buf,
    int64_t* out_len,
    int32_t* out_rows
);

/**
 * Run a prepared statement and pack every row, in the
 * stoolap_rows_fetch_all() format, in one call and without a rows handle.
 *
 * Runs inside tx when tx is not NULL. The buffer belongs to the statement:
 * it stays valid until the next call on the statement or
 * stoolap_stmt_finalize(), and must NOT be freed. On error, read
 * stoolap_stmt_errmsg(stmt).
 */
int32_t stoolap_stmt_query_all(
    StoolapStmt* stmt,
    StoolapTx* tx,
    const StoolapValue* params,
    int32_t params_len,
    const uint8_t** out_buf,
    int64_t* out_len
);

/**
 * stoolap_stmt_query_all() with named parameters (:name).
 */
int32_t stoolap_stmt_query_named_all(
    StoolapStmt* stmt,
    StoolapTx* tx,
    const StoolapNamedParam* params,
    int32_t params_len,
    const uint8_t** out_buf,
    int64_t* out_len
);

/**
 * Run a query with positional parameters and pack every row, in the
 * stoolap_rows_fetch_all() format, in one call and without a rows handle.
 *
 * Runs inside tx when tx is not NULL; a tx begun on another database than
 * db (a stoolap_clone() of it is the same one) is an error. The buffer
 * belongs to db: it stays valid until the next call on db or
 * stoolap_close(), and must NOT be freed. On error, read
 * stoolap_errmsg(db).
 */
int32_t stoolap_query_params_all(
    StoolapDB* db,
    StoolapTx* tx,
    const char* sql,
    const StoolapValue* params,
    int32_t params_len,
    const uint8_t** out_buf,
    int64_t* out_len
);

/**
 * stoolap_query_params_all() with named parameters (:name).
 */
int32_t stoolap_query_named_all(
    StoolapDB* db,
    StoolapTx* tx,
    const char* sql,
    const StoolapNamedParam* params,
    int32_t params_len,
    const uint8_t** out_buf,
    int64_t* out_len
);

/* =========================================================================
 * Memory management
 * ========================================================================= */

/**
 * Free a string allocated by the library.
 * Safe to call with NULL (no-op).
 * Only use for strings explicitly documented as "must be freed".
 */
void stoolap_string_free(char* s);

#ifdef __cplusplus
}
#endif

#endif /* STOOLAP_H */
