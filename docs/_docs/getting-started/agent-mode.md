---
layout: doc
title: CLI Agent Mode
category: Getting Started
order: 7
---

# CLI Agent Mode

`stoolap --agent` runs SQL for a program to read: an AI coding agent, a test script or a benchmark harness. It writes one JSON object per line on standard output, one per statement, and nothing else there. A program reads every answer, error and time as data, without parsing the table the interactive CLI prints.

```bash
stoolap --agent -e "SELECT 1 AS a; SELECT nope"
```

```
{"stoolap":"0.5.2","commit":"...","build":"release","features":["parallel","jemalloc"],"dsn":"memory://"}
{"stmt":1,"line":1,"ok":true,"columns":["a"],"types":["INTEGER"],"rows":[[1]],"row_count":1,"hash":"ff4ea0efc5072510","order":"unordered"}
{"stmt":2,"line":1,"ok":false,"error":{"kind":"column_not_found","message":"column 'nope' not found"}}
{"done":true,"statements":2,"failed":1,"first_failed":2,"open_transaction":false}
```

`stoolap --agent --help` prints a short guide to agent mode in place of the general help. It describes the build it runs in, so an agent can read it before its first run.

## Turning it on

- `--agent` turns agent mode on, and so does the environment variable `STOOLAP_AGENT=1`. `--no-agent` turns it off whatever the variable says.
- It is never turned on by detecting a pipe or another program: `stoolap -e ... | cat` prints the table as before.
- In agent mode the CLI never prompts. It reads `-e`, `-f` or standard input as a script, and `-d` names the database (`memory://` when absent).

```bash
stoolap --agent -e "SELECT COUNT(*) FROM orders" -d file:///path/to/db
stoolap --agent -f script.sql
printf 'CREATE TABLE t (id INTEGER PRIMARY KEY);\nSELECT * FROM t;\n' | stoolap --agent
```

## Reading the output

Every line is a JSON object. The first names the build, each statement gives one line in input order, and the last sums up the run.

```bash
# Only the failed statements
stoolap --agent -f script.sql | jq -c 'select(.ok == false)'

# The rows of the third statement
stoolap --agent -f script.sql | jq -c 'select(.stmt == 3) | .rows'
```

A script run with `-f`:

```sql
CREATE TABLE orders (id INTEGER PRIMARY KEY, customer TEXT NOT NULL, total FLOAT);
CREATE INDEX idx_customer ON orders (customer);
INSERT INTO orders VALUES (1, 'alice', 10.5), (2, 'bob', 20.0), (3, 'alice', 7.25);
SELECT customer, SUM(total) AS spent FROM orders GROUP BY customer ORDER BY customer;
EXPLAIN SELECT * FROM orders WHERE customer = 'bob';
```

gives:

```
{"stoolap":"0.5.2","commit":"...","build":"release","features":["parallel","jemalloc"],"dsn":"memory://"}
{"stmt":1,"line":1,"ok":true,"rows_affected":0}
{"stmt":2,"line":2,"ok":true,"rows_affected":0}
{"stmt":3,"line":3,"ok":true,"rows_affected":3}
{"stmt":4,"line":4,"ok":true,"columns":["customer","spent"],"types":["TEXT","FLOAT"],"rows":[["alice",17.75],["bob",20.0]],"row_count":2,"hash":"676a79f5451ae1c3","order":"ordered"}
{"stmt":5,"line":5,"ok":true,"plan":["Project id, customer, total","  Filter","    IndexGet orders customer = 'bob'","    else IndexScan orders (customer = 'bob')","      Index idx_customer (customer =)"]}
{"done":true,"statements":5,"failed":0,"open_transaction":false}
```

### The first line

It names the version, the commit, whether the build is a debug or a release build, its features and the connection string. The `features` list includes `test-failpoints` and `test-filedb` if enabled at build time. With `test-filedb`, `memory://` opens a temporary file-backed database. Check that the lists match before comparing two builds. Times mean something only from `"build":"release"`: a debug build runs many times slower. Quote the commit with any number you report from a run.

### A statement's line

- `"stmt"` is the statement's number and `"line"` the line of the input it starts on.
- A query gives `"columns"`, `"types"`, `"rows"` and `"row_count"`, the number of rows it produced.
- A statement without rows gives `"rows_affected"`, the rows it wrote: an INSERT with ON CONFLICT DO UPDATE counts the rows it inserted or updated, and DO NOTHING leaves the skipped ones out. DDL gives 0.
- EXPLAIN gives its plan as `"plan"`, an array of its lines.
- Values are JSON: NULL is `null`, a JSON value is written as itself, a VECTOR as an array, a TIMESTAMP as an RFC 3339 string, and a FLOAT's NaN and infinities as the strings `"NaN"`, `"Infinity"` and `"-Infinity"`.
- `"types"` gives each column's type over every row the statement produced, `null` when the column holds only NULL. A column whose values have more than one type is `"MIXED"`, and only its values are written with their type: `{"t":"TEXT","v":"x"}`.
- The first 40 rows are shown (`-l N` for another number, `-l 0` for all). When rows were left out the line adds `"shown"` and `"truncated":true`. The limit cuts the output only: the statement still produces every row, and `"row_count"` and `"hash"` count them all.
- A text or JSON value longer than 1,000 characters is cut, and the line adds `"cells_truncated":true`; `--full` keeps them whole.
- `--no-rows` leaves `"rows"` out of every line and keeps `"types"`, `"row_count"`, `"hash"` and the times.

### A failed statement

A failed statement gives `"ok":false` and an `"error"` with its `"kind"` and `"message"`. The kind is one word per kind of engine error, the name `Error::kind()` gives in the Rust API, such as `parse`, `table_not_found`, `column_not_found`, `unique_constraint`, `primary_key_constraint`, `write_conflict` or `query_cancelled`. Match on the kind, not on the message.

- A parse error adds the `"line"` and `"column"` of the input it is at.
- A statement the timeout cancelled adds `"timeout_ms"`, the connection's timeout at that point, and a `"hint"` naming `-t`:

```
{"stmt":1,"line":1,"ok":false,"error":{"kind":"query_cancelled","message":"query cancelled","timeout_ms":50,"hint":"the statement timeout of 50 ms was reached; -t MS sets it, -t 0 turns it off"}}
```

A failed statement does not stop the run: the statements after it run. `--on-error stop` stops at the first failure, and the summary counts the statements it skipped.

### The summary

The last line gives the statements, the failed ones, the first that failed, and whether a transaction was still open at the end. A transaction left open is rolled back when the CLI closes the database.

### Exit status

0 when every statement passed, 1 when a statement failed, 2 for an unknown or wrong option. A reader that stops reading, as `| head` does, ends the run with status 1 and nothing on standard error.

## Comparing answers

`"hash"` is a 64-bit hash of every row a statement produced, those the limit left out included, over the values and their types, so `1` and `'1'`, or NULL and `'NULL'`, differ. It is defined by the CLI, not by a hasher of the build, so it is the same in every build: two builds, or two runs, that give a statement the same hash gave it the same rows.

A statement with an ORDER BY outside every parenthesis has `"order":"ordered"`, and its hash follows the order of its rows. Any other statement has `"order":"unordered"`, and the order of its rows does not change its hash, since that order is not defined.

The hash covers the rows only: `SELECT 1 AS a` and `SELECT 1 AS b` have the same hash, and a write has none. To check that a change keeps the answers of a script's queries and writes, run it on both builds and compare the hash with the rest of each statement's answer, its column names and types, its row count, the rows a write changed, and its error. The lines of EXPLAIN (`"plan"`) and of the dot commands such as `.schema` are left out; compare those fields by name when you need them:

```bash
keep='{stmt, ok, columns, types, order, row_count, rows_affected, hash, error}'
diff <(./old/stoolap --agent --no-rows -f queries.sql | jq -c "$keep") \
     <(./new/stoolap --agent --no-rows -f queries.sql | jq -c "$keep")
```

## Measuring

`--timing` adds `"elapsed_us"` to each statement's line: the engine's time for it, parsing, planning, executing and producing every row, those the limit leaves out included. The time spent writing the line is measured apart and left out. Without `--timing` the output holds no times. Times are microseconds to the nanosecond, such as `7.625`.

`--repeat N` runs each statement that only reads N times in the same process, and `--warmup M` adds M runs after the first that are not measured. A statement that only reads starts with SELECT, WITH, VALUES, SHOW or DESCRIBE and holds no INSERT, UPDATE or DELETE outside parentheses. A write runs once, and so does EXPLAIN, since EXPLAIN ANALYZE runs what it explains. The line adds `"repeat"`:

```bash
stoolap --agent --no-rows --timing --repeat 20 --warmup 3 -f bench.sql
```

```
{"stmt":2,"line":2,"ok":true,"columns":["k","n"],"types":["INTEGER","INTEGER"],"row_count":100,"hash":"dd52ab1644721a18","order":"ordered","repeat":{"runs":20,"warmup":3,"first_us":5477.774,"min_us":4780.277,"p50_us":4831.188,"p90_us":4899.396,"max_us":4954.289},"elapsed_us":5477.774}
```

- `"first_us"` is the first run, which pays for parsing, planning and cold caches; with `--timing`, `"elapsed_us"` is the same run. The other figures are the measured runs after the warmup, their quantiles by nearest rank.
- The repeated runs reuse what the engine keeps from one statement to the next, the plan cache and the decoded row groups among them, as any repeated statement does.
- A statement run once says why: `"repeat":{"runs":1,"skipped":"not_read_only"}` for a write, `"explain"` for EXPLAIN.
- A later run that fails stops the repeats and adds `"failed"` with its message. The line stays `"ok":true` with the first run's rows, and the statement counts as failed in the summary, its case and `--on-error stop`.
- Use `--no-rows` while measuring: the rows are still produced and hashed, only not written.
- Measure with a release build.

`--repeat` and `--warmup` work without `--agent` too, and print `Ran 20 times after 3 warmup runs: first ..., then min ..., p50 ..., p90 ..., max ...` after the result.

## Scenarios in their own databases

A line `-- @case <name>` between statements starts a case. The statements after it, up to the next case, run in a new in-memory database of their own, and their lines carry `"case"`. One process can so run many scenarios that each need a fresh database.

```sql
-- @case empty table
CREATE TABLE t (id INTEGER PRIMARY KEY, name TEXT);
SELECT COUNT(*) AS n FROM t;
-- @case duplicate key
CREATE TABLE t (id INTEGER PRIMARY KEY, name TEXT);
INSERT INTO t VALUES (1, 'a');
INSERT INTO t VALUES (1, 'b');
```

```
{"stmt":1,"case":"empty table","line":2,"ok":true,"rows_affected":0}
{"stmt":2,"case":"empty table","line":3,"ok":true,"columns":["n"],"types":["INTEGER"],"rows":[[0]],"row_count":1,"hash":"8c681a0673d5145e","order":"unordered"}
{"stmt":3,"case":"duplicate key","line":5,"ok":true,"rows_affected":0}
{"stmt":4,"case":"duplicate key","line":6,"ok":true,"rows_affected":1}
{"stmt":5,"case":"duplicate key","line":7,"ok":false,"error":{"kind":"primary_key_constraint","message":"primary key constraint failed with 1 already exists in this table"}}
{"done":true,"statements":5,"failed":1,"first_failed":5,"open_transaction":false,"cases":[{"name":"empty table","statements":2,"failed":0,"open_transaction":false},{"name":"duplicate key","statements":3,"failed":1,"open_transaction":false}]}
```

The statements before the first case run in the `-d` database. The summary adds `"cases"`, each with its statements, its failed ones and whether it left a transaction open. With `--on-error stop` a failure skips the rest of its case only.

## Looking at a database

A line starting with a dot between statements is a command of the CLI. It gives a line with `"command"` in place of a statement's result. Write it on a line of its own.

- `.schema` gives every table with its CREATE TABLE, its indexes and its row count, and the views; `.schema <table>` gives one table.
- `.stats` gives `PRAGMA MEMORY_STATS`, `VOLUME_STATS` and `INDEX_STATS` as arrays of objects.
- An unknown command fails with kind `unknown_command`.

```
{"stmt":4,"line":4,"ok":true,"command":".schema","tables":[{"table":"orders","create":"CREATE TABLE orders (id INTEGER PRIMARY KEY, customer TEXT NOT NULL, total FLOAT)","indexes":[{"table_name":"orders","index_name":"idx_customer","column_name":"customer","index_type":"BTREE","is_unique":false,"options":""}],"row_count":3}],"views":[]}
```

## Parameters

A comment `-- PARAMS: <values>` on a statement's line, or on the line before it, gives the values of its parameters `$1`, `$2`, ...:

```sql
SELECT * FROM orders WHERE customer = $1 AND total > $2; -- PARAMS: 'alice', 5
```

The values are SQL literals, read as `SELECT <values>` reads them: a text in single quotes (`'it''s'`, `'a, b'`), `-5`, `1.5`, `TRUE`, `NULL`, `DATE '2024-01-02'` or `INTERVAL '1 day'`. A bare word, a function, a subquery or a second statement fails the statement with kind `params`, and none of it runs. A statement given more or fewer values than it takes fails with kind `invalid_argument`.

## Timeouts

In agent mode every statement has a timeout of 30 seconds, so a runaway query cannot hold an agent forever. `-t MS` sets another, `-t 0` turns it off, and a `query_timeout` in the connection string is used when `-t` is absent.

## Options

| Option | Meaning |
|--------|---------|
| `--agent`, `STOOLAP_AGENT=1` | Turn agent mode on |
| `--no-agent` | Turn it off whatever the variable says |
| `-d`, `--db` | The database, `memory://` by default |
| `-e`, `-f`, standard input | The script |
| `-l N` | Rows shown per statement, 40 by default, `0` for all |
| `--full` | Keep text and JSON cells over 1,000 characters whole |
| `--no-rows` | Leave the rows out, keep types, counts, hashes and times |
| `--timing` | Add each statement's engine time |
| `--repeat N`, `--warmup M` | Run each read N times after M unmeasured runs |
| `-t MS` | Statement timeout, 30000 in agent mode, `0` for none |
| `--on-error stop` | Stop at the first failure (`continue` by default) |

## Telling an agent about it

An AI coding agent works best with the guide in front of it. A line in the project's instructions for the agent is enough:

```
To run SQL against Stoolap, use `stoolap --agent` (read `stoolap --agent --help` first).
Each statement gives one JSON line: check "ok", match errors by "error.kind",
compare answers by "hash", and measure with a release build and --repeat.
```

The interactive CLI, its table output and `-j` are described in the [Quick Start Tutorial]({% link _docs/getting-started/quickstart.md %}).
