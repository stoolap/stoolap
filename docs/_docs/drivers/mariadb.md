---
layout: doc
title: MariaDB Storage Engine
category: Drivers
order: 13
icon: mariadb
---

# MariaDB Storage Engine

The MariaDB storage engine stores MariaDB tables in Stoolap. A table created with `ENGINE=STOOLAP` keeps its rows, indexes and transactions in Stoolap, while MariaDB stays in front of it: its SQL parser and optimizer, its client protocol and drivers, users and privileges, and its tools all work as they do with any other engine.

The plugin also hands whole statements to Stoolap's executor when it can translate them exactly: a SELECT over Stoolap tables, a derived table, a UNION, and a single-table UPDATE or DELETE. What it cannot translate exactly stays with MariaDB, which reads and writes the table row by row through the engine.

The aim is InnoDB's behaviour: results, errors, affected-row counts and constraint checks should match. The differences that remain are listed in [Differences from InnoDB](#differences-from-innodb).

The plugin is released as version 0.5.2 with Stoolap 0.5.2 linked in. Its maturity is alpha.

## Requirements

| | |
| --- | --- |
| MariaDB | 11.4 or 11.8 |
| Platforms | Linux x86_64, macOS arm64 |
| Stoolap | 0.5.2, linked into the plugin; nothing else to install |

A storage engine loads only into the exact MariaDB version it was built for. MariaDB refuses a plugin built for another version, another patch release of the same series included, with `API version for STORAGE ENGINE plugin STOOLAP not supported by this version of the server`. Each release package therefore names the server version it was built against.

## Installation

### Release packages

Download the package for your server from [GitHub Releases](https://github.com/stoolap/stoolap-mariadb/releases). Release 0.5.2 has:

| Package | Server |
| --- | --- |
| `stoolap-mariadb-v0.5.2-mariadb-11.4.14-linux-x86_64.tar.gz` | MariaDB 11.4.14 from MariaDB's repository, Linux x86_64 |
| `stoolap-mariadb-v0.5.2-mariadb-11.8.10-linux-x86_64.tar.gz` | MariaDB 11.8.10 from MariaDB's repository, Linux x86_64 |
| `stoolap-mariadb-v0.5.2-mariadb-11.4.14-darwin-arm64.tar.gz` | MariaDB 11.4.14 from Homebrew, macOS arm64 |
| `stoolap-mariadb-v0.5.2-mariadb-11.8.10-darwin-arm64.tar.gz` | MariaDB 11.8.10 from Homebrew, macOS arm64 |

Each package holds `ha_stoolap.so` and an `INSTALL.txt`. Copy the library into the server's plugin directory:

```bash
tar xzf stoolap-mariadb-v0.5.2-mariadb-11.8.10-linux-x86_64.tar.gz
sudo install -m 0755 stoolap-mariadb-v0.5.2-mariadb-11.8.10-linux-x86_64/ha_stoolap.so \
    "$(mariadb -NBe "SELECT @@plugin_dir")"
```

The plugin directory is `/usr/lib/mysql/plugin` on Debian and Ubuntu and `/opt/homebrew/opt/mariadb@11.8/lib/plugin` on Homebrew. On Debian and Ubuntu keep the plugin there: their AppArmor profile lets `mariadbd` load plugins only from its own plugin directory, and a plugin elsewhere fails with `failed to map segment from shared object`.

### Loading the plugin

The server loads plugins of GAMMA maturity and above by default, so start `mariadbd` with `--plugin-maturity=alpha` (or set `plugin_maturity = alpha` in its configuration file). Then install the plugin once:

```sql
INSTALL SONAME 'ha_stoolap';
SELECT ENGINE, SUPPORT, TRANSACTIONS, XA, SAVEPOINTS
FROM information_schema.ENGINES WHERE ENGINE = 'STOOLAP';
SELECT PLUGIN_NAME, PLUGIN_AUTH_VERSION, PLUGIN_STATUS, PLUGIN_MATURITY
FROM information_schema.PLUGINS WHERE PLUGIN_NAME = 'STOOLAP';
```

```text
Query OK, 0 rows affected (0.003 sec)

+---------+---------+--------------+------+------------+
| ENGINE  | SUPPORT | TRANSACTIONS | XA   | SAVEPOINTS |
+---------+---------+--------------+------+------------+
| STOOLAP | YES     | YES          | NO   | YES        |
+---------+---------+--------------+------+------------+

+-------------+---------------------+---------------+-----------------+
| PLUGIN_NAME | PLUGIN_AUTH_VERSION | PLUGIN_STATUS | PLUGIN_MATURITY |
+-------------+---------------------+---------------+-----------------+
| STOOLAP     | 0.5.2               | ACTIVE        | Alpha           |
+-------------+---------------------+---------------+-----------------+
```

`PLUGIN_AUTH_VERSION` holds the plugin's release. `INSTALL SONAME` records the plugin in `mysql.plugin`, so the server loads it again at every start. To load it only for one start, pass `--plugin-load-add=ha_stoolap.so` instead.

### Building from source

The plugin builds with CMake against the server's private headers (`handler.h`, `sql_class.h`), from the same version as the server it will load into, and needs a Rust toolchain, 1.89 or newer. Ubuntu's and Debian's own MariaDB dev packages leave the private headers out; `scripts/server-headers.sh` in the repository makes them from the server's source package. MariaDB's own packages (`libmariadb-dev`) and Homebrew's ship them.

```bash
git clone https://github.com/stoolap/stoolap-mariadb.git
cd stoolap-mariadb
cmake -S . -B build
cmake --build build -j
# build/ha_stoolap.so; build/mariadb-version.txt names the server version
```

Pass `-DMariaDB_ROOT=<prefix>` or `-DMariaDB_INCLUDE_DIR=<directory holding handler.h>` when CMake does not find the headers. The repository's README has the full instructions.

## Creating Tables

Name the engine in `CREATE TABLE`, or make it the session's default with `SET default_storage_engine = STOOLAP`:

```sql
CREATE DATABASE shop;
USE shop;
CREATE TABLE customers (
  id INT AUTO_INCREMENT PRIMARY KEY,
  email VARCHAR(255) COLLATE utf8mb4_bin NOT NULL,
  name VARCHAR(100) NOT NULL,
  created DATETIME(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6),
  UNIQUE KEY uk_email (email)
) ENGINE=STOOLAP;
INSERT INTO customers (email, name) VALUES ('ada@example.com', 'Ada'), ('linus@example.com', 'Linus');
SELECT id, email, name FROM customers ORDER BY id;
```

```text
Query OK, 2 rows affected (0.000 sec)
Records: 2  Duplicates: 0  Warnings: 0

+----+-------------------+-------+
| id | email             | name  |
+----+-------------------+-------+
|  1 | ada@example.com   | Ada   |
|  2 | linus@example.com | Linus |
+----+-------------------+-------+
```

## Type Mapping

Each MariaDB type is stored so that Stoolap compares and orders it as MariaDB does. Reading a value back gives the MariaDB value that was written.

| MariaDB type | Stored in Stoolap as | Value |
| --- | --- | --- |
| TINYINT, SMALLINT, MEDIUMINT, INT, BIGINT, YEAR, BIT, BOOLEAN | INTEGER | as is; `BIGINT UNSIGNED` up to 2^63 - 1 |
| FLOAT, DOUBLE | FLOAT | as is |
| DECIMAL | TEXT | the decimal string |
| CHAR, VARCHAR, TEXT in utf8 / utf8mb4 / ascii | TEXT | as is |
| CHAR, VARCHAR, TEXT in other character sets; BINARY, VARBINARY, BLOB | TEXT | the bytes in hexadecimal, which keeps their order |
| DATE, DATETIME, TIME | INTEGER | MariaDB's packed time value: years 0000 to 9999, zero and partial dates, negative times |
| TIMESTAMP | INTEGER | UTC microseconds since 1970, independent of `time_zone` |
| ENUM, SET | INTEGER | the index or bit mask MariaDB orders by |
| JSON | TEXT | the document text |
| INET6, UUID and other plugin types | TEXT | their text form |

```sql
CREATE TABLE type_demo (
  id BIGINT PRIMARY KEY,
  i INT, u BIGINT UNSIGNED, d DOUBLE, n DECIMAL(10,2),
  s VARCHAR(20), b VARBINARY(8), e ENUM('red','green'),
  dt DATETIME(6), ts TIMESTAMP(6) NULL, j JSON, ok BOOLEAN
) ENGINE=STOOLAP;
INSERT INTO type_demo VALUES (1, -2147483648, 9223372036854775807, 0.1, 12345678.90,
  'çay ☕', X'00FF', 'green', '9999-12-31 23:59:59.999999', '2038-01-19 03:14:07.123456',
  '{"a": [1, 2]}', TRUE);
INSERT INTO type_demo (id, u) VALUES (2, 18446744073709551615);
SELECT i, u, d, n, s, HEX(b) AS b, e, dt, ts, j, ok FROM type_demo\G
```

```text
Query OK, 1 row affected (0.000 sec)

ERROR 1112 (42000): Table 'type_demo' uses an extension that doesn't exist in this MariaDB version

*************************** 1. row ***************************
 i: -2147483648
 u: 9223372036854775807
 d: 0.1
 n: 12345678.90
 s: çay ☕
 b: 00FF
 e: green
dt: 9999-12-31 23:59:59.999999
ts: 2038-01-19 03:14:07.123456
 j: {"a": [1, 2]}
ok: 1
1 row in set (0.000 sec)
```

A `BIGINT UNSIGNED` value above 2^63 - 1 is refused with error 1112, since Stoolap's INTEGER is signed 64-bit.

## Keys and AUTO_INCREMENT

| Key | Rule |
| --- | --- |
| Single-column `PRIMARY KEY` | Its type must be one Stoolap stores as an INTEGER: the integer types, DATE, DATETIME, TIME, TIMESTAMP, ENUM, SET, YEAR, BIT |
| Composite `PRIMARY KEY` | Any types |
| `UNIQUE`, single-column or composite | Any types; on a case-insensitive collation it refuses what the collation holds equal |
| `KEY` / `CREATE INDEX` | One Stoolap index over all of the key's parts |
| Prefix key (`a(3)`) as PRIMARY KEY or UNIQUE | Refused |
| `FOREIGN KEY` | Single-column, to a PRIMARY KEY or UNIQUE column; RESTRICT, NO ACTION, CASCADE, SET NULL |

A single-column PRIMARY KEY of another type is refused:

```sql
CREATE TABLE codes (code VARCHAR(10) COLLATE utf8mb4_bin PRIMARY KEY) ENGINE=STOOLAP;
```

```text
ERROR 1296 (HY000): stoolap: parse error: PRIMARY KEY column 'code' must be INTEGER type, got Text. Only INTEGER PRIMARY KEY is supported.
```

A composite key may hold any type, and a duplicate is reported as MariaDB reports it:

```sql
CREATE TABLE line_items (order_id INT NOT NULL, line INT NOT NULL, sku VARCHAR(20) NOT NULL,
  PRIMARY KEY (order_id, line)) ENGINE=STOOLAP;
INSERT INTO line_items VALUES (1, 1, 'A-1'), (1, 2, 'B-7');
INSERT INTO line_items VALUES (1, 2, 'C-3');
```

```text
Query OK, 2 rows affected (0.000 sec)
Records: 2  Duplicates: 0  Warnings: 0

ERROR 1062 (23000): Duplicate entry '1-2' for key 'PRIMARY'
```

`AUTO_INCREMENT` on the single-column integer PRIMARY KEY takes its ids from Stoolap's own counter, which survives a restart and matches InnoDB's: ids of deleted rows are not handed out again, and `ALTER TABLE ... AUTO_INCREMENT = n` sets the next id. `AUTO_INCREMENT` on another column (a part of a composite key, or a column with its own `KEY`) is handed out by the plugin and recomputed from `MAX(col) + 1` after a copying ALTER, a RENAME or an index change.

## Transactions and Isolation

Transactions, `ROLLBACK`, `SAVEPOINT`, `ROLLBACK TO SAVEPOINT` and `RELEASE SAVEPOINT` work as with InnoDB. A failed statement inside a transaction is undone as a whole and the transaction goes on. XA and two-phase commit are not supported.

| MariaDB isolation level | Stoolap |
| --- | --- |
| `READ UNCOMMITTED`, `READ COMMITTED` | READ COMMITTED: each statement sees what was committed when it started |
| `REPEATABLE READ` (MariaDB's default), `SERIALIZABLE` | SNAPSHOT: the transaction sees what was committed when it began |

Two sessions, A and B, on the `tickets` table:

```text
-- REPEATABLE READ: A's snapshot does not see B's insert
A> SET SESSION TRANSACTION ISOLATION LEVEL REPEATABLE READ;
A> START TRANSACTION;
A> SELECT COUNT(*) FROM tickets;                -- 3
B> INSERT INTO tickets VALUES (4, 'open', 3);
A> SELECT COUNT(*) FROM tickets;                -- 3
A> COMMIT;
A> SELECT COUNT(*) FROM tickets;                -- 4

-- READ COMMITTED: the next statement sees it
A> SET SESSION TRANSACTION ISOLATION LEVEL READ COMMITTED;
A> START TRANSACTION;
A> SELECT COUNT(*) FROM tickets;                -- 4
B> INSERT INTO tickets VALUES (5, 'open', 3);
A> SELECT COUNT(*) FROM tickets;                -- 5
A> COMMIT;
```

### Write conflicts

Stoolap does not lock rows. When two transactions write the same row, the second write fails at once instead of waiting for the first transaction to end, and the client gets error 1213. MariaDB clients and frameworks treat 1213 as "roll back and run the transaction again".

```text
A> BEGIN;
A> UPDATE tickets SET owner = 5 WHERE id = 1;
    Query OK, 1 row affected
B> BEGIN;
B> UPDATE tickets SET owner = 6 WHERE id = 1;
    ERROR 1213 (40001): Deadlock found when trying to get lock; try restarting transaction
B> ROLLBACK;
A> COMMIT;
```

## Errors

Each Stoolap error is classified and raised as the MariaDB error a client expects:

| Stoolap error | MariaDB error |
| --- | --- |
| PRIMARY KEY or UNIQUE violation | 1062 `ER_DUP_ENTRY`, naming the key |
| Missing parent row of a FOREIGN KEY | 1452 `ER_NO_REFERENCED_ROW_2` |
| Parent row or table still referenced | 1451 `ER_ROW_IS_REFERENCED_2` |
| Write conflict, aborted transaction, schema change during the statement (the errors Stoolap marks retryable) | 1213 `ER_LOCK_DEADLOCK`: retry the transaction |
| Write to a table Stoolap's open left read-only | 1036 `ER_OPEN_AS_READONLY` |
| Table exists / table not found | 1050 / 1146 |
| Integer arithmetic past BIGINT, DOUBLE arithmetic past the largest DOUBLE | 1690 `ER_DATA_OUT_OF_RANGE` |
| Anything else | 1296 with Stoolap's message |

An error found at COMMIT is raised with the same number. MariaDB checks NOT NULL and CHECK constraints itself, before a row reaches Stoolap.

```sql
INSERT INTO customers (email, name) VALUES ('ada@example.com', 'Ada 2');
CREATE TABLE payments (id INT PRIMARY KEY, customer_id INT NOT NULL,
  FOREIGN KEY (customer_id) REFERENCES customers (id)) ENGINE=STOOLAP;
INSERT INTO payments VALUES (1, 99);
INSERT INTO payments VALUES (1, 1);
DELETE FROM customers WHERE id = 1;
INSERT INTO customers (email, name) VALUES (NULL, 'Nobody');
```

```text
ERROR 1062 (23000): Duplicate entry 'ada@example.com' for key 'uk_email'
Query OK, 0 rows affected
ERROR 1452 (23000): Cannot add or update a child row: a foreign key constraint fails
Query OK, 1 row affected
ERROR 1451 (23000): Cannot delete or update a parent row: a foreign key constraint fails
ERROR 1048 (23000): Column 'email' cannot be null
```

## Pushdown

When every table of a SELECT is a Stoolap table and every expression has an exact Stoolap equivalent, the whole statement runs in Stoolap's executor. `EXPLAIN` shows it as `PUSHED SELECT`, `PUSHED UNION` or `PUSHED DERIVED`:

```sql
CREATE TABLE tickets (id INT PRIMARY KEY, state VARCHAR(10) COLLATE utf8mb4_nopad_bin NOT NULL,
  owner INT NOT NULL) ENGINE=STOOLAP;
INSERT INTO tickets VALUES (1, 'open', 1), (2, 'closed', 1), (3, 'open', 2);
EXPLAIN SELECT owner, COUNT(*) FROM tickets WHERE state = 'open' GROUP BY owner;
```

```text
+------+---------------+-------+------+---------------+------+---------+------+------+-------+
| id   | select_type   | table | type | possible_keys | key  | key_len | ref  | rows | Extra |
+------+---------------+-------+------+---------------+------+---------+------+------+-------+
|    1 | PUSHED SELECT | NULL  | NULL | NULL          | NULL | NULL    | NULL | NULL | NULL  |
+------+---------------+-------+------+---------------+------+---------+------+------+-------+
```

```sql
CREATE TABLE orders (
  id INT PRIMARY KEY,
  customer_id INT NOT NULL,
  total DOUBLE NOT NULL,
  status VARCHAR(10) COLLATE utf8mb4_bin NOT NULL,
  KEY idx_customer (customer_id)
) ENGINE=STOOLAP;
INSERT INTO orders VALUES (1, 1, 20.5, 'paid'), (2, 1, 7.25, 'open'), (3, 2, 99.0, 'paid'), (4, 2, 15.0, 'paid');
EXPLAIN SELECT id FROM orders WHERE customer_id = 2 UNION ALL SELECT id FROM orders WHERE total > 50;
```

```text
+------+--------------+-------+------+---------------+------+---------+------+------+-------+
| id   | select_type  | table | type | possible_keys | key  | key_len | ref  | rows | Extra |
+------+--------------+-------+------+---------------+------+---------+------+------+-------+
| NULL | PUSHED UNION | NULL  | NULL | NULL          | NULL | NULL    | NULL | NULL | NULL  |
+------+--------------+-------+------+---------------+------+---------+------+------+-------+
```

A single-table UPDATE or DELETE runs as one Stoolap statement in the same way. `Stoolap_direct_modify_hits` counts those.

What stays with MariaDB, which then reads the table through the engine row by row, as with any engine:

- A comparison, sort, GROUP BY or DISTINCT on a string whose collation is not a binary NO PAD one. MariaDB 11.8's default collation is case-insensitive, and `utf8mb4_bin` pads trailing spaces, so give string columns that queries compare `utf8mb4_nopad_bin` for them to push, or set `stoolap_trust_binary_strings = 1` for data where a byte comparison gives the same answer.
- DECIMAL arithmetic, integer `/`, `LIKE`, `LENGTH`, `ROUND`, `SUBSTRING`, CAST, `TRIM`, `UPPER` and `LOWER`, `WITH TIES` and `SQL_CALC_FOUND_ROWS`.
- An UPDATE that sets a PRIMARY KEY or UNIQUE column, that writes a value needing conversion, or that names one row by its primary key (MariaDB reads and writes that row directly, which is faster than a statement for one row); a table with CHECK constraints, triggers or `ON UPDATE CURRENT_TIMESTAMP`; ORDER BY / LIMIT in UPDATE and DELETE, and multi-table statements.

With `SET SESSION stoolap_explain_pushdown = 1` the server's error log shows each pushed statement with Stoolap's plan, and why a statement was not pushed:

```text
[Note] stoolap[explain]: SELECT COUNT(*) FROM "shop_1orders" AS t0 WHERE ((t0."total" > 10))
[Note] stoolap[explain]:   Aggregate COUNT(*)
[Note] stoolap[explain]:     StorageFiltered shop_1orders (t0.total > 10)
[Note] stoolap[explain]:     else SeqScan shop_1orders (total > 10)
[Note] stoolap[explain]: not pushed: LIKE
```

## Storage

The plugin opens one Stoolap database for the whole server, named by `stoolap_dsn`, which is read only at startup:

| `stoolap_dsn` | Storage |
| --- | --- |
| `memory://` (the default) | In memory; the tables' rows are gone when the server stops, while MariaDB keeps their definitions |
| `file:///path` | On disk at `/path`, with a write-ahead log and checkpoints; committed rows survive a restart and a crash |

Start the server with `--stoolap-dsn=file:///var/lib/stoolap` (or `stoolap_dsn = file:///var/lib/stoolap` in its configuration file):

```sql
SHOW VARIABLES LIKE 'stoolap_dsn';
CREATE DATABASE app;
CREATE TABLE app.events (id BIGINT AUTO_INCREMENT PRIMARY KEY,
  kind VARCHAR(20) COLLATE utf8mb4_nopad_bin NOT NULL, at DATETIME(6) NOT NULL) ENGINE=STOOLAP;
INSERT INTO app.events (kind, at) VALUES ('signup', '2026-12-01 09:00:00'), ('login', '2026-12-01 09:05:30.25');
-- after a restart of the server
SELECT id, kind, at FROM app.events ORDER BY id;
```

```text
+---------------+-------------------------+
| Variable_name | Value                   |
+---------------+-------------------------+
| stoolap_dsn   | file:///var/lib/stoolap |
+---------------+-------------------------+

+----+--------+----------------------------+
| id | kind   | at                         |
+----+--------+----------------------------+
|  1 | signup | 2026-12-01 09:00:00.000000 |
|  2 | login  | 2026-12-01 09:05:30.250000 |
+----+--------+----------------------------+
```

The directory holds Stoolap's files; MariaDB's datadir keeps only the table definitions:

```text
db.lock
volumes/a599dc9f9a82edc1c3fb62fd13e769d6/manifest.bin
volumes/a599dc9f9a82edc1c3fb62fd13e769d6/vol_0006620ab0ddfc7b.vol
wal/checkpoint.meta
wal/wal_00000001-20261207-125156-lsn-5.log
```

Each table keeps its files under `volumes/<id>/`. Copy the directory only while the server is stopped; `mariadb-dump` exports the tables while it runs.

## Configuration

| Variable | Scope | Default | Meaning |
| --- | --- | --- | --- |
| `stoolap_dsn` | startup only | `memory://` | Stoolap's database: `memory://` or `file:///path` |
| `stoolap_trust_binary_strings` | session | `OFF` | Push string comparisons, sorts and groups on any collation as byte comparisons. Only for data where that gives the same answer (ASCII, one letter case) |
| `stoolap_explain_pushdown` | session | `OFF` | Log each pushed statement with Stoolap's plan, and why a statement was not pushed |
| `stoolap_perf_trace` | global | `OFF` | Fill the `Stoolap_perf_*` timing counters (costs about 50 ns per pushed row) |

## Status Variables

`SHOW STATUS LIKE 'Stoolap%'`:

| Variable | Meaning |
| --- | --- |
| `Stoolap_pushdown_hits` | Statements the pushdown took |
| `Stoolap_pushdown_misses` | Statements the pushdown left to MariaDB |
| `Stoolap_direct_modify_hits` | UPDATE and DELETE statements that ran as one Stoolap statement |
| `Stoolap_buffered_scans` | Table reads through the engine |
| `Stoolap_buffered_rows` | Rows those reads delivered |
| `Stoolap_records_live_counts` | Row counts the plugin's caches could not answer and counted in Stoolap |
| `Stoolap_unmapped_errors` | Stoolap errors no class covers, raised as 1296 |
| `Stoolap_perf_query_count`, `Stoolap_perf_next_row_count` | Pushed statements and rows, with `stoolap_perf_trace = ON` |
| `Stoolap_perf_factory_setup_ns`, `Stoolap_perf_eager_query_ns`, `Stoolap_perf_init_scan_ns`, `Stoolap_perf_next_row_ns`, `Stoolap_perf_end_scan_ns` | Time spent in each phase of pushed statements, in nanoseconds, with `stoolap_perf_trace = ON` |

## Differences from InnoDB

Types and keys:
- A single-column PRIMARY KEY must be stored as an INTEGER: a VARCHAR, BINARY, DECIMAL or DOUBLE one is refused (1296). A composite PRIMARY KEY may hold any type.
- A `BIGINT UNSIGNED` value above 2^63 - 1 is refused (1112).
- A UNIQUE key on `utf8mb4_bin` ignores PAD SPACE: `'a'` and `'a '` are both accepted.

AUTO_INCREMENT:
- An AUTO_INCREMENT column other than the PRIMARY KEY is recomputed from `MAX(col) + 1` after a copying ALTER, a RENAME or an index change, so the ids of deleted top rows are handed out again.

FOREIGN KEYs:
- Composite FOREIGN KEYs, and a FOREIGN KEY to an indexed non-unique column or to a case-insensitive UNIQUE column, are refused.
- A row whose FOREIGN KEY names that row itself can be deleted, or its key moved together with the value naming it; InnoDB refuses both (1451).
- An ON UPDATE CASCADE or SET NULL that comes back into its own table runs; InnoDB refuses it (1451).
- `TRUNCATE` of a table a FOREIGN KEY names is refused (1451) only while a child row names one of its rows; InnoDB refuses it always (1701).
- Under `foreign_key_checks = 0`, a parent whose child stays is not dropped (1451). Listed with its children in one `DROP TABLE`, it is dropped.
- A child INSERT beside an uncommitted parent DELETE fails at once with 1213; InnoDB waits for the parent's lock and then fails with 1452.

Transactions and locking:
- A write conflict fails at once with 1213 instead of waiting for the other transaction.
- XA and two-phase commit are not supported.
- `LOCK TABLES` with `autocommit = 0` runs the statements after COMMIT in autocommit.

DDL:
- A copying `ALTER TABLE` reports the rows it copied as affected rows, and does not run online: `LOCK=NONE` is refused (1846) and writes wait for the ALTER. An ALTER that adds, drops or renames one column, changes a default, adds or drops a non-unique index or sets `AUTO_INCREMENT` runs in place.
- A copying `ALTER TABLE` of a table another table's FOREIGN KEY names is refused (1296).
- Generated columns and `COMPRESSED` BLOB / TEXT columns are refused.

Other:
- "Rows matched" of an UPDATE that runs in Stoolap comes from a count taken before it; in autocommit, a commit between the two can change it. Affected rows are exact.
- `ALTER TABLE ... AUTO_INCREMENT = n` below the next id stops past the ids of rows deleted after Stoolap wrote them to disk, until compaction removes them; InnoDB goes down to `MAX + 1`.

## Upgrading

Plugin 0.5.2 links Stoolap 0.5.2. A `file://` database that plugin 0.5.2 has opened does not open with plugin 0.5.1 or earlier: Stoolap 0.5.2 moves each table's files under an id of its own and writes manifest version 9, which 0.5.1 refuses with `unsupported manifest version 9`. Copy the database directory, with the server stopped, before the upgrade if you may need to go back. The first open after the upgrade moves the existing tables once.

Install the package built for your exact server version, and replace the plugin again when the server is upgraded to another patch release.
