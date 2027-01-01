---
layout: doc
title: EXPLAIN
category: SQL Features
order: 13
---

# EXPLAIN

The EXPLAIN command shows the query execution plan that Stoolap will use to execute a query. EXPLAIN ANALYZE runs the query and shows the same plan with the time the run took and the rows it returned.

## Basic Syntax

```sql
-- Show planned execution strategy
EXPLAIN query;

-- Run the query and show the plan with its time and rows
EXPLAIN ANALYZE query;
```

## EXPLAIN

Shows the execution plan without running the query.

A SELECT over one table, view, CTE, derived table, VALUES list or table function is planned once, when it is prepared, and EXPLAIN prints that plan: the steps the rows go through, outermost first, each indented under the step it feeds. The access at the bottom is the one the run takes, and the indexes it names are the ones it reads. A SELECT over one of these sources whose WHERE or select list holds a subquery prints its plan the same way, as [Subqueries Over One Source](#subqueries-over-one-source) shows. Other statements (joins, window functions, DISTINCT or a set operation over anything but a table, an aggregate that reads its rows with no source of its own) print the format shown in their own sections below. EXPLAIN ANALYZE prints the same lines EXPLAIN prints.

### Sequential Scan

When no suitable index exists:

```sql
EXPLAIN SELECT * FROM users;
```

Output:
```
plan
----
Project id, name, email
  SeqScan users
```

### Primary Key Lookup

When filtering by primary key, the row is read by its key:

```sql
EXPLAIN SELECT * FROM users WHERE id = 1;
```

Output:
```
plan
----
Project id, name, email
  PkGet users id = 1
  else IndexScan users (id = 1)
    PkKey
```

A run whose key is not an integer takes the read after `else`.

An equality on a column with a unique index of its own reads the one row that index names. The row is still judged by the whole WHERE:

```sql
CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT, email TEXT UNIQUE);
EXPLAIN SELECT id, name FROM users WHERE email = 'alice@example.com';
```

Output:
```
plan
----
Project id, name
  Filter
    UniqueGet users email = 'alice@example.com'
    else IndexScan users (email = 'alice@example.com')
      Index unique_users_email (email =)
```

A run inside a transaction, or one while a commit is publishing to the table, takes the read after `else`.

An UPDATE or DELETE whose WHERE is the primary key's equality reads its row the same way, when it has no RETURNING or WITH, keeps no foreign key, sets no primary key, and runs no CHECK on a column it sets. Its SET values show in column order:

```sql
EXPLAIN UPDATE users SET email = 'new@example.com' WHERE id = 1;
```

Output:
```
plan
----
Update users SET email = 'new@example.com'
  PkGet users id = 1
  else IndexScan users (id = 1)
    PkKey
```

An UPDATE whose WHERE ANDs the key's equality with other conditions takes the same plan. The row the key names is written only when the whole WHERE holds for it, which the `Filter` line shows:

```sql
EXPLAIN UPDATE users SET email = 'new@example.com' WHERE id = 1 AND email <> 'new@example.com';
```

Output:
```
plan
----
Update users SET email = 'new@example.com'
  PkGet users id = 1
    Filter: ((id = 1) AND (email <> 'new@example.com'))
  else IndexScan users ((id = 1) AND (email <> 'new@example.com'))
    PkKey
```

Any other UPDATE or DELETE shows the rows it reads as a SELECT of its WHERE shows them: a primary key range or IN list, or an index, under an `IndexScan` line, else a `SeqScan`. A parameter counts as the value it is bound to, as in a run, except a LIKE pattern: `name LIKE $1` shows `LIKE prefix, if the bound pattern has one`, since a run whose pattern starts with `%` does not take that read; the `Paths:` line of EXPLAIN ANALYZE shows the read the run took. A WHERE whose subquery gives the keys shows `Scan` and `read chosen per run, over its sets`, as a SELECT does: each run picks its read once the subquery's rows are known. Every row it reads is judged by the whole WHERE, sealed rows included:

```sql
EXPLAIN UPDATE users SET name = 'x' WHERE email = 'a';
EXPLAIN DELETE FROM users WHERE id BETWEEN 10 AND 20;
EXPLAIN DELETE FROM users WHERE name = 'x';
```

Output:
```
plan
----
UPDATE users
  Set: 1 column(s)
  IndexScan users (email = 'a')
    Index unique_users_email (email =)

DELETE FROM users
  IndexScan users id BETWEEN 10 AND 20
    Index __pk_users_id (id range)

DELETE FROM users
  SeqScan users (name = 'x')
```

### Index Scan

When using an index for equality, the scan line shows the condition every row it reads is judged by, and the line under it the index that finds the rows:

```sql
CREATE INDEX idx_category ON products(category);
EXPLAIN SELECT * FROM products WHERE category = 'Electronics';
```

Output:
```
plan
----
Project id, name, category, value
  IndexScan products (category = 'Electronics')
    Index idx_category (category =)
```

### Index Range Scan

When using an index for range queries:

```sql
CREATE INDEX idx_value ON products(value);
EXPLAIN SELECT * FROM products WHERE value > 100;
```

Output:
```
plan
----
Project id, name, category, value
  IndexScan products (value > 100)
    Index idx_value (value range)
```

### Several Indexes

Conditions on several indexed columns joined by AND read the rows every index names; joined by OR, the rows any index names. An OR with a branch no index answers is scanned.

An AND starts from the index whose key holds the fewest rows, counted at each run from the indexes themselves, whatever order the conditions are written in: `Intersect, fewest rows first`. An index holding more than four times the rows already found is not read; its condition is checked on those rows. Several equalities that a key read can take show as `IndexGet t by the fewest of ...`, the read taking the one whose index holds the fewest rows:

```sql
EXPLAIN SELECT name FROM products WHERE category = 'Electronics' AND value > 15;
EXPLAIN SELECT * FROM products WHERE category = 'Books' OR value > 25;
```

Output:
```
plan
----
Project name
  Filter
    IndexGet products category = 'Electronics'
    else IndexScan products ((category = 'Electronics') AND (value > 15))
      Intersect, fewest rows first
        Index idx_category (category =)
        Index idx_value (value range)

plan
----
Project id, name, category, value
  IndexScan products ((category = 'Books') OR (value > 25))
    Union
      Index idx_category (category =)
      Index idx_value (value range)
```

An `IndexGet` run reads the rows sealed to volumes through each volume's side file for the index, and the rows not sealed yet through the index itself. It takes the read after `else` inside a transaction, under snapshot isolation, while a commit is publishing to the table, when the key holds more than 256 rows or more than one row in twenty of a volume, when a volume has no side file for the index (one sealed before the index was made, until `PRAGMA INDEX_BACKFILL` builds it), and, for `by the fewest of`, whenever the table holds sealed rows. When a run takes the read after `else`, `PRAGMA INDEX_READ_STATS` counts each volume's side file decision once, the one that read makes; pages the run read before it declined may be read again.

A `<>` on a column a B-tree index holds shows `<> as two ranges, if the value holds most rows`. Each run counts in the index the rows that hold the value and the rows on either side of it: when the value holds at least as many, the run reads the two ranges around it, otherwise it scans. So `status <> 'done'` reads the few rows that are not done, and `status <> 'open'`, with few rows open, scans. The `Paths:` line of EXPLAIN ANALYZE shows which one the run took. A Hash, Bitmap or BOOLEAN index is not read for a `<>`.

An OR whose operands an index reads only some of is read by every row, unless a LIMIT stops the read: then the indexed operands are read first, and a scan finds the rest only if they do not fill it. The plan shows both:

```sql
EXPLAIN SELECT * FROM products WHERE category = 'Books' OR name = 'Pen' LIMIT 1;
```

Output:
```
plan
----
Limit 1
  Project id, name, category, value
    IndexScan products ((category = 'Books') OR (name = 'Pen')) to a LIMIT
      MixedOr
        Index idx_category (category =)
        Scan
    else SeqScan products ((category = 'Books') OR (name = 'Pen'))
```

A multi-column index shows as `CompositeIndex name (a =, b range)`: equalities on its leading columns and a range, with an upper bound, on the next one.

### Aggregates Over One Table

COUNT, SUM, AVG, MIN and MAX over a whole table, with no WHERE or GROUP BY, are answered from what the table keeps without reading its rows: its row count, an index's count of distinct values, a column's sum and bounds (`Stats`). A single MIN or MAX of a column with a B-tree index, or of the primary key, reads the index's first or last key (`IndexBound`). A run the table cannot answer that way takes the line after `else`, down to reading every row:

```sql
EXPLAIN SELECT COUNT(*), SUM(value) FROM products;
EXPLAIN SELECT MAX(id) FROM products;
```

Output:
```
plan
----
Aggregate COUNT(*), SUM(value)
  Stats products
  else SeqScan products

plan
----
Aggregate MAX(id)
  IndexBound products (id)
  else Stats products
  else SeqScan products
```

With a WHERE, the table computes the calls over the rows the WHERE passes (`StorageFiltered`) when its volumes can: the WHERE is an AND of comparisons of a column with a value, of two columns that are numbers or timestamps, such as `b > a`, or of arithmetic over number columns, such as `value * stock > 100`. Otherwise the rows are read by the scan after `else`, through the indexes the WHERE can use:

```sql
EXPLAIN SELECT SUM(value) FROM products WHERE value > 15;
```

Output:
```
plan
----
Aggregate SUM(value)
  StorageFiltered products (value > 15)
  else IndexScan products (value > 15)
    Index idx_value (value range)
```

The table also computes COUNT, SUM, AVG, MIN and MAX of an expression over the table's unqualified columns, such as `SUM(value * stock)`, `SUM(ABS(value))` or `COUNT(CASE WHEN stock > 0 THEN 1 END)`: arithmetic, functions, CASE and CAST, numbers and parameters, anything that gives the same value for the same row. It runs the expression as the statement would, so the values and errors are the same. A call with DISTINCT or FILTER, a correlated subquery, or a function that draws a new value per call or per statement, such as `RANDOM()` or `NOW()`, is left to the rows the scan reads. Without a WHERE such a call shows `StorageFiltered` with no condition, since the statistics cannot answer it:

```sql
EXPLAIN SELECT SUM(value * stock) FROM products;
```

Output:
```
plan
----
Aggregate SUM(value * stock)
  StorageFiltered products
  else SeqScan products
```

### Aggregation

A GROUP BY of one column or of several plain columns shows its groups after `by`. The table computes the groups itself when it can (`StorageGrouped`), with a WHERE over the rows the WHERE passes; the groups of one column read in the order of its index, each by its rows, stop once a LIMIT's groups pass the HAVING (`SortedStream`); otherwise every row is read and grouped. The table computes COUNT, SUM, AVG, MIN and MAX of a column or of an expression over columns, and FIRST and LAST of a number, timestamp or boolean column by one ORDER BY column that is a number or a timestamp, such as `FIRST(price ORDER BY ts)`. A HAVING naming no column but the group columns judges the groups the table computes when the index walk does not take it:

```sql
EXPLAIN SELECT category, SUM(value) FROM products GROUP BY category;
EXPLAIN SELECT category, COUNT(*) FROM products GROUP BY category HAVING COUNT(*) > 1;
EXPLAIN SELECT category, SUM(value) FROM products GROUP BY category HAVING SUM(value) > 100;
```

Output:
```
plan
----
Aggregate category, SUM(value) by category
  StorageGrouped products (category)
  else SeqScan products

plan
----
Having (COUNT(*) > 1)
  Aggregate category, COUNT(*) by category
    SortedStream products (category)
    else SeqScan products

plan
----
Having (SUM(value) > 100)
  Aggregate category, SUM(value) by category
    StorageGrouped products (category)
    else SeqScan products
```

Several group columns are named in their order:

```sql
EXPLAIN SELECT category, name, SUM(value) FROM products GROUP BY category, name;
```

Output:
```
plan
----
Aggregate category, name, SUM(value) by category, name
  StorageGrouped products (category, name)
  else SeqScan products
```

With a WHERE, the WHERE follows the group columns; the rows are read by the scan after `else` when the volumes cannot compute the groups:

```sql
EXPLAIN SELECT category, SUM(value) FROM products WHERE value > 0 GROUP BY category;
```

Output:
```
plan
----
Aggregate category, SUM(value) by category
  StorageGrouped products (category) (value > 0)
  else IndexScan products (value > 0)
    Index idx_value (value range)
```

Any other grouping over one table, with an expression among its keys, ROLLUP, CUBE or GROUPING SETS, groups the rows its read passes, and a HAVING without GROUP BY judges the one row:

```sql
EXPLAIN SELECT category, SUM(value) FROM products WHERE value > 0 GROUP BY category, LOWER(name);
```

Output:
```
plan
----
Aggregate category, SUM(value) by category, LOWER(name)
  IndexScan products (value > 0)
    Index idx_value (value range)
```

The scan line is the same one a planned statement prints: the access rule that chooses its keys or indexes is one rule for every path. Window functions over the groups show as a `Window` step over the HAVING and the aggregate:

```sql
EXPLAIN SELECT category, SUM(value), RANK() OVER (ORDER BY SUM(value) DESC) FROM products GROUP BY category HAVING COUNT(*) > 1;
```

Output:
```
plan
----
Window RANK() OVER (ORDER BY SUM(value) DESC)
  Having (COUNT(*) > 1)
    Aggregate category, SUM(value) by category
      SeqScan products
```

A DISTINCT ON keeps the first group of each key, as the sort under it orders them; a key the SELECT list does not compute is computed over each group beside it:

```sql
EXPLAIN SELECT DISTINCT ON (category) category, name, SUM(value) FROM products GROUP BY category, name ORDER BY category, SUM(value) DESC;
```

Output:
```
plan
----
DistinctOn category
  Sort category ASC, SUM(value) DESC
    Aggregate category, name, SUM(value) by category, name
      StorageGrouped products (category, name)
      else SeqScan products
```

A window that names a `WINDOW` definition shows as the `Window` step any window does, `Window RANK() OVER w`. A grouped statement with a subquery prints the format of the path that runs it.

An aggregate over a view, a CTE, a derived table, a VALUES list or a table function groups the rows its source gives, read once, with the source's plan under it (a derived table that only names columns and filters is read as its table instead, as [Views, CTEs and Derived Tables](#views-ctes-and-derived-tables) shows):

```sql
EXPLAIN SELECT category, COUNT(*) FROM (SELECT DISTINCT category, name FROM products WHERE value > 0) p GROUP BY category;
```

Output:
```
plan
----
Aggregate category, COUNT(*) by category
  Derived p
    Aggregate category, name by category, name
      StorageGrouped products (category, name) (value > 0)
      else IndexScan products (value > 0)
        Index idx_value (value range)
```

### Views, CTEs and Derived Tables

A statement over a view, a CTE, a derived table, a VALUES list or a table function reads the rows its source gives and judges each by the whole WHERE, shown after the source's name. The plan of the statement the rows come from is indented under it, in the format of the path that runs it:

```sql
EXPLAIN SELECT name FROM (SELECT id, UPPER(name) AS name, value FROM products) p WHERE value > 15 ORDER BY name LIMIT 2;
```

Output:
```
plan
----
Limit 2
  TopN name ASC
    Project name
      Derived p (value > 15)
        Project id, name, value
          SeqScan products
```

A derived table directly in a SELECT's FROM whose query reads one table, selects only its columns, each under one name, and has at most a WHERE is read as that table: its WHERE and the statement's are both asked of the table's rows, so the statement takes the paths, indexes and aggregates it takes over the table. Both WHEREs may hold only comparisons, `IS` tests, `IN` lists and `BETWEEN`s of columns, literals and parameters, joined by `AND`, `OR` and `NOT`, which give no error on any row; the derived table's WHERE reads only its table's columns, never its own SELECT aliases. The statement's WHERE holds no parameter, and compares a column only with a literal of the column's type (an integer for a FLOAT column too), NULL or a column of the same type, since a derived table's columns have no type and a literal such as `'2026-01-01'` compares with a TIMESTAMP column otherwise. The statement must hold no subquery, window function or CTE, and no item of the statement may carry the name of another of the table's columns, as `SELECT v AS id, id AS v` does. Its answer, its column names and its errors are the ones the derived table gives:

```sql
EXPLAIN SELECT name FROM (SELECT id, name, value FROM products) p WHERE value > 15 ORDER BY name LIMIT 2;
```

Output:
```
plan
----
Limit 2
  Project name
    TopK products name ASC (value > 15)
    else TopN name ASC
      IndexScan products (value > 15)
        Index idx_value (value range)
```

A CTE read once, with no column list, runs as a derived table and shows as one. Any other CTE runs before the statement and shows as `Cte`, with its query's plan under it.

Window functions over a source's rows show as a `Window` step over the source, with the ORDER BY and LIMIT above it, as over a table:

```sql
EXPLAIN SELECT name, ROW_NUMBER() OVER (ORDER BY value DESC) AS rn
FROM (SELECT name, value FROM products WHERE value > 10) p ORDER BY rn LIMIT 2;
```

Output:
```
plan
----
Limit 2
  TopN rn ASC
    Window ROW_NUMBER() OVER (ORDER BY value DESC)
      Derived p
        Project name, value
          IndexScan products (value > 10)
            Index idx_value (value range)
```

### Subqueries Over One Source

A SELECT over one table, view, CTE, derived table, VALUES list or table function, or with no FROM, whose WHERE or select list holds a subquery is planned once too, and EXPLAIN prints its plan, then `Prepared: yes` and its subqueries. Over a source that is not a table, the rows the source gives are each judged by the whole WHERE, its subqueries included, shown after the source's name as in [Views, CTEs and Derived Tables](#views-ctes-and-derived-tables). Over a table, a subquery that reads no enclosing row and is compared with a column in a top-level AND, or any other such value that reads no row, is read once per run and taken by the scan as a parameter is, so the plan's index is the one the run reads. It shows as written:

```sql
EXPLAIN SELECT name FROM products WHERE value > (SELECT AVG(amount) FROM orders);
```

Output:
```
plan
----
Project name
  IndexScan products (value > (SELECT AVG(amount) FROM orders))
    Index idx_value (value range)
Prepared: yes
Subqueries:
  1: scalar over orders, once per run
```

A column tested with `IN`, `ANY` or `ALL` against a subquery, or an `EXISTS` that reads the row, reads its rows by the members or keys the subquery gives, which only a run knows. The scan shows what it takes before them, and each run picks its read once they are known:

```sql
EXPLAIN SELECT name FROM products WHERE id IN (SELECT product_id FROM orders WHERE customer_id = 7);
```

Output:
```
plan
----
Project name
  Filter
    Scan products
      read chosen per run, over its sets
Prepared: yes
Subqueries:
  1: IN over orders, once per run
```

Every CTE of the statement runs before it. One that is not the statement's source, such as a CTE only a subquery reads, is listed after the subqueries under `Ctes:`, with its query's plan under its name:

```sql
EXPLAIN WITH big AS (SELECT amount FROM orders WHERE amount > 100)
SELECT name FROM products WHERE value > (SELECT AVG(amount) FROM big);
```

Output:
```
plan
----
Project name
  IndexScan products (value > (SELECT AVG(amount) FROM big))
    Index idx_value (value range)
Prepared: yes
Subqueries:
  1: scalar over big, once per run
Ctes:
  big
    Project amount
      SeqScan orders (amount > 100)
```

### Hash Join

When joining tables:

```sql
EXPLAIN SELECT o.id, c.name
FROM orders o
JOIN customers c ON o.customer_id = c.id;
```

Output:
```
plan
----
SELECT
  Columns: o.id, c.name
  -> Hash Join (INNER Join) (rows=1)
     Join Cond: (o.customer_id = c.id)
    -> Seq Scan on orders
       Alias: o
    -> Seq Scan on customers
       Alias: c
```

### Sorting

When using ORDER BY:

```sql
EXPLAIN SELECT * FROM products ORDER BY value DESC;
```

Output:
```
plan
----
Sort value DESC
  Project id, name, category, value
    SeqScan products
```

Under a LIMIT, an ORDER BY of one column reads the rows in that order instead of sorting them all: through the column's index or the primary key (`IndexOrder`), from a lower bound on the primary key (`Keyset`), or by the table's top-k scan (`TopK`). A run the table cannot answer that way takes the next line after `else`: the top-k scan, then a `TopN` over the read beneath it, which keeps only the rows the LIMIT keeps:

```sql
EXPLAIN SELECT * FROM products ORDER BY value DESC LIMIT 5;
EXPLAIN SELECT * FROM products WHERE id > 1 ORDER BY id LIMIT 5;
```

Output:
```
plan
----
Limit 5
  Project id, name, category, value
    IndexOrder products value DESC
    else TopK products value DESC
    else TopN value DESC
      SeqScan products

plan
----
Limit 5
  Project id, name, category, value
    Keyset products id ASC (id > 1)
    else TopK products id ASC (id > 1)
    else TopN id ASC
      IndexScan products (id > 1)
        Index __pk_products_id (id range)
```

With no WHERE, an ORDER BY of several columns in one direction, all ASC or all DESC, reads the rows the same way through a multi-column index whose leading columns are those columns, in that order: `IndexOrder` names them all, and each column's NULLs go where the ORDER BY puts them. Under an OFFSET that reaches past a quarter of the table's rows, inside a transaction holding rows of its own, over a FLOAT column or over sealed rows, the run takes the `TopN` after `else` instead:

```sql
CREATE INDEX idx_category_value ON products (category, value);
EXPLAIN SELECT * FROM products ORDER BY category, value LIMIT 5;
```

Output:
```
plan
----
Limit 5
  Project id, name, category, value
    IndexOrder products category, value ASC
    else TopN category ASC, value ASC
      SeqScan products
```

A LIMIT or OFFSET given as a parameter or a subquery is read on each run and takes the same plan; EXPLAIN shows it as written:

```sql
EXPLAIN SELECT * FROM products ORDER BY value DESC LIMIT $1;
```

Output:
```
plan
----
Limit $1
  Project id, name, category, value
    IndexOrder products value DESC
    else TopK products value DESC
    else TopN value DESC
      SeqScan products
```

A WHERE with a term that reads no column, such as a parameter or a literal comparison, reads no row on a run where that term is not true:

```sql
EXPLAIN SELECT * FROM products WHERE 1 = 0 AND value > 15;
```

Output:
```
plan
----
Project id, name, category, value
  Empty unless (1 = 0)
  else IndexScan products ((1 = 0) AND (value > 15))
    Index idx_value (value range)
```

A DISTINCT is taken over the projected rows, before the ORDER BY. A DISTINCT of one column with no WHERE reads the distinct values the table keeps for that column in its index or its volumes, and scans when it keeps none, or when the transaction running it has written to the table:

```sql
EXPLAIN SELECT DISTINCT category FROM products;
```

Output:
```
plan
----
Distinct
  Project category
    DistinctValues products (category)
    else SeqScan products
```

A DISTINCT ON keeps the first row of each key once the rows are sorted:

```sql
EXPLAIN SELECT DISTINCT ON (category) category, name FROM products ORDER BY category, value DESC;
```

Output:
```
plan
----
DistinctOn category
  Sort category ASC, value DESC
    Project category, name
      SeqScan products
```

Window functions are computed over every row the read passes, and the SELECT list with them. With no WHERE, a read through an index may give the rows already grouped by the one PARTITION BY column every window shares, or ordered by the first window's ORDER BY column when that column holds no NULL. Under a LIMIT with no ORDER BY, DISTINCT or DISTINCT ON, the partitions are read one at a time until the LIMIT has its rows:

```sql
EXPLAIN SELECT name, RANK() OVER (PARTITION BY category ORDER BY value DESC) AS r FROM products LIMIT 5;
```

Output:
```
plan
----
Limit 5
  Window RANK() OVER (PARTITION BY category ORDER BY value DESC)
    PartitionsByIndex products (category) one at a time to the LIMIT
    else SeqScan products
```

The ORDER BY, DISTINCT and LIMIT are taken over the window step's rows:

```sql
EXPLAIN SELECT name, SUM(value) OVER (PARTITION BY category) AS total FROM products WHERE value > 10 ORDER BY total DESC;
```

Output:
```
plan
----
Sort total DESC
  Window SUM(value) OVER (PARTITION BY category)
    IndexScan products (value > 10)
      Index idx_value (value range)
```

A set operation over a table shows its first branch's plan and, beside it, each other branch as EXPLAIN shows that statement on its own. The ORDER BY and LIMIT above it are the whole statement's:

```sql
EXPLAIN SELECT name FROM products WHERE value > 15
UNION SELECT category FROM products ORDER BY name LIMIT 5;
```

Output:
```
plan
----
Limit 5
  TopN name ASC
    UNION
      Project name
        IndexScan products (value > 15)
          Index idx_value (value range)
      SELECT
        Columns: category
        -> Seq Scan on products
```

A UNION ALL without ORDER BY or DISTINCT needs at most LIMIT + OFFSET rows from its first branch, which shows that bound as a `Limit` step of its own, `Limit (2 + 1)` under `LIMIT 2 OFFSET 1`; a grouped branch reads only the groups the bound needs where the table's index walk can stop.

## EXPLAIN ANALYZE

Runs the statement and prints the plan EXPLAIN prints, line for line, with the time the run took and the rows it returned on the top line; only its subqueries are listed as the run held them, as [Subqueries](#subqueries) below says.

```sql
EXPLAIN ANALYZE SELECT id FROM products WHERE value > 15;
```

Output:
```
plan
----
Project id (actual time=1.53ms, rows=2)
  SeqScan products (value > 15)
```

| Field | Description |
|-------|-------------|
| actual time | The time the statement took to run, its rows read to the end |
| rows | The rows the statement returned; for an `INSERT`, `UPDATE` or `DELETE` without `RETURNING`, the rows it affected: those inserted or deleted, and every row an `UPDATE` matched, a row its `SET` left unchanged included |

The other lines are the plan's, and `rows=` on a join line is the estimate. EXPLAIN ANALYZE of an `INSERT`, `UPDATE` or `DELETE` performs the write.

### Paths

Where the plan names alternatives (a line starting with `else`), or a join or an aggregate is chosen per run, the last line says what the run took: `Paths:`, each path it took in the order first taken, as `family.name`, with `xN` after one taken more than once.

```sql
EXPLAIN ANALYZE SELECT t.id FROM t JOIN u ON u.tid = t.id WHERE t.x = 1;
```

```
...
Paths: scan.index, join.index_nested_loop
```

| Family | Paths |
|--------|-------|
| `scan` | the read of a table's rows in memory, as the table took it: `seq` every row, `index` the rows the keys or an index name, `index_streamed` the rows an index names, read as a join with a LIMIT asks for them, `index_walked` the rows of an index's range, read in chunks until the LIMIT is met, `parallel_filter` the rows read judged by the WHERE on the thread pool. A key or index the table cannot use for the values given, such as `id = 1.5` on an INTEGER key, is read as `seq` |
| `key_read` | `pk_get`, `unique_get`, `index_get`, `key_members` (an `IN` list on the primary key), `row_ids` (`_rowid_`), `block_point_rows`, `block_point_value` (a subquery's primary key equality) |
| `order_limit` | `prepared_index_ordered`, `prepared_keyset`, `prepared_top_k`, `prepared_top_rows`, `prepared_project_first`, `prepared_index_keys`, `prepared_block_cut`, `top_n`, `computed_keys`, `vector_search`, `join_index_sort`, `cte_order_limit_pushdown` |
| `aggregate` | `stats`, `index_bound`, `index_count`, `storage_filtered`, `storage_grouped`, `streaming_group_by`, `hash_groups`, `global_scan`, `prepared_block`, `general` |
| `join` | `index_nested_loop`, `batch_index_nested_loop`, `grouped_index_join`, `limit_hash`, `parallel_hash`, `hash`, `nested_loop` |
| `distinct` | `rows`, `values`, `scan` |
| `volume` | what an aggregate under a WHERE left unread in the sealed volumes because a zone map showed that every row passes: `condition_proved` a condition tested on no row of a volume, `statistics` the rows of a volume with no condition left to test, answered by the statistics it keeps. Until compaction rewrites a volume file written by v0.4.2 or earlier, its statistics answer only a count of a column that may hold a zero or an empty text, or that is no number or text, and with 65,536 rows or fewer it proves no condition on such a column |

A run's first execution of a statement can take another path than the runs after it, which read the plan the first one held. The line lists the paths taken on the thread that runs the statement, a subquery's reads included, and a statement none of whose reads is named prints no `Paths:` line. Rows sealed to volumes are read by their zone maps, bloom filters and side files, which no path but those of `volume` names: on a table whose rows are all sealed, `scan.seq` is the read of its empty in-memory part.

### Subqueries

For a statement that runs its subqueries as [prepared subqueries]({% link _docs/sql-features/subqueries.md %}#prepared-subqueries), EXPLAIN ANALYZE ends with the `Subqueries:` section the run held, in place of every `Subqueries:` section EXPLAIN prints, a derived table's included: one line per subquery, numbered from 1, nested ones included, and so are the subqueries of its `LIMIT` and `OFFSET` and of its derived tables, set operation branches, CTEs and join sides that the run prepared. A view keeps its subqueries in its own plan, which EXPLAIN ANALYZE of the view's query lists. A subquery that runs as a statement of its own lists that statement's subqueries under its line, numbered after it, such as `1.1`. Each line says what the subquery tests, what it reads and how it answers:

```sql
EXPLAIN ANALYZE SELECT id FROM t WHERE EXISTS (SELECT 1 FROM w WHERE w.k = t.k);
```

```
Project id (actual time=1.58ms, rows=2)
  Filter
    Scan t
      read chosen per run, over its sets
Prepared: yes
Subqueries:
  1: EXISTS over w, per call: a keyed set, or where the index on k makes probing cheaper: its pushed conditions
```

A subquery's clauses may read one of its `SELECT` aliases in several places. The subqueries of that item are listed once for all of them, or once for each when they may draw a new value at each read, as with `RANDOM()`, or name a source as a view is named, even a CTE of their own.

| Answer | Meaning |
|--------|---------|
| once per run | It reads no enclosing query: computed once per execution |
| once per row of N | It reads only values of subquery N's enclosing row: computed once for each such row |
| per call | Computed for each row that asks it |
| a statement | It runs as a statement of its own, such as one over a join |
| a keyed set, or where the index on k makes probing cheaper: ... | Each execution chooses on its first call: a probe per call when an index on `k` answers it and the enclosing rows are few or its `LIMIT` is small, else the keyed set, whose rows of every key are read once and each call looks its key up. A subquery whose WHERE asks more than the key probes only while the table holds no sealed rows, and its probes read at most a quarter of the table's rows in all, since a probe reads every row of a key the rest rejects: each call counts its key's rows in the index first, and a key past what is left switches the execution to the keyed set |
| the count the index on k holds, else a scan | A `COUNT(*)` of one equality is counted from the index where it answers for the call |
| the row its key names | The equality on the primary key reads that one row |
| its pushed conditions, a scan | The rows the conditions the scan takes pass, or every row |
| its pushed conditions, the first rows by ts where the table reads them in that order | A subquery whose WHERE the scan takes whole, ordered by the one column `ts` with a `LIMIT`, such as `(SELECT v FROM e WHERE e.k = q.k ORDER BY e.ts DESC LIMIT 1)`: each call reads only the rows its `LIMIT` and `OFFSET` keep, by the table's top-k read the same statement with the value written in takes (`TopK`); where no index walks the rows in that order (none on the WHERE's equality columns followed by `ts`, a FLOAT column), where unsealed rows are left that the walk cannot read (a primary key range, a NULL key), and where the transaction wrote to the table, the rows the conditions pass |

### Comparing Estimated vs Actual

A join line's `rows=` is the estimate the join's choices read, and the top line's `rows=` what the statement returned. A join of two filtered tables shows both:

```sql
EXPLAIN ANALYZE SELECT t.id FROM t JOIN u ON u.tid = t.id WHERE t.x = 1;
```

If the estimate differs much from the rows returned:
- Run `ANALYZE table_name` to update statistics
- Consider adding an index for the condition

## Plan Components

### Access Methods

For a planned single-table SELECT:

| Component | Description |
|-----------|-------------|
| SeqScan | Full table scan; the condition after the table name is the one each row is judged by |
| PkGet | Reads the one row the primary key names |
| UniqueGet | Reads the one row a unique index of one column names for its equality |
| IndexScan | Reads the rows the indexes under it name, each judged by the condition after the table name |
| Index | One index and what it reads: an equality (`=`), an `IN` list, a `LIKE prefix`, a `range` or a `<>` as the two ranges around its value, which a run reads only when the value holds most of the rows. A Hash or Bitmap index supports none of a `LIKE prefix`, a `range` and a `<>` read. For a LIKE whose pattern is a parameter, `LIKE prefix, if the bound pattern has one`: a run whose pattern has no prefix does not take that read, and finds its rows by the plan's other reads or a scan |
| CompositeIndex | A multi-column index: equalities on its leading columns, a range on the next one |
| PkKey, PkKeys | Rows a primary key equality or IN list names, inside an IndexScan |
| Intersect, Union | The rows every index under it names, read from the index holding the fewest rows, or the rows any of them names |
| MixedOr | A read that stops at a LIMIT, of a WHERE that is one OR: the rows its indexed operands name, then a scan asking the others (`Scan`) |
| IndexOrder, Keyset, TopK | Rows read in ORDER BY order under a LIMIT, with no sort of every row; for window functions, rows in their ORDER BY column's order |
| DistinctValues | The distinct values the table keeps for one column, for a DISTINCT of that column with no WHERE |
| PartitionsByIndex | Rows grouped by the window functions' PARTITION BY column through its index, or a partition at a time to the LIMIT |
| Derived, View, Cte | The rows of a derived table, a view or a CTE, each judged by the condition after its name; the plan of its query is under it |
| Values, Function | The rows of a VALUES list or a table function, each judged by the condition after its name |
| OneRow | The one row a SELECT without FROM reads |
| Aggregate | The one row of COUNT, SUM, AVG, MIN and MAX over a table or a source, or its groups after `by`, from the line under it |
| Stats | Those values from what the table keeps: row count, distinct count, column sum and bounds |
| IndexBound | A MIN or MAX from the first or last key of the column's index |
| StorageFiltered | The calls the table computes over the rows the WHERE passes |
| StorageGrouped | The groups the table computes over its rows |
| SortedStream | The groups in the order of the column's index, each read by its rows |
| Having | The groups the HAVING keeps |
| Empty unless | The WHERE's terms that read no column; a run where they are not true reads no row |
| else | The read a run takes when the table cannot answer the line above it |
| Filter | The part of the WHERE judged after the scan |
| Project | The output columns |
| Window | The window functions over the rows the read passes, and the SELECT list over them |
| Distinct | The first row of each output value |
| DistinctOn | The first row of each DISTINCT ON key, over the sorted rows |
| UNION, UNION ALL, INTERSECT, EXCEPT | A set operation over its first branch's rows and each other branch's |
| TopN | The ORDER BY under a LIMIT, keeping only the rows the LIMIT keeps |
| Sort | The ORDER BY over every row |
| Limit | The LIMIT and OFFSET |

For other statements:

| Component | Description |
|-----------|-------------|
| Seq Scan | Full table scan (reads all rows) |
| IndexScan | Reads the rows its keys or indexes name, listed under it |
| Filter | Condition applied after scan |

### Join Methods

| Component | Description |
|-----------|-------------|
| Hash Join | Builds hash table, probes with other table |
| Nested Loop | Loops over each row combination |
| Join Cond | Join condition |

### Modifiers

| Component | Description |
|-----------|-------------|
| Group By | Columns for aggregation |
| Order By | Sort specification |
| Limit | Row count limit |
| Alias | Table alias in query |
| Prepared | For a WHERE with a subquery, or a join whose ON holds one: `yes` when the statement runs as a [prepared subquery]({% link _docs/sql-features/subqueries.md %}#prepared-subqueries), otherwise `no` and the reason |

## Row Estimate

A join printed in the general format carries the rows it is estimated to give:

```
-> Hash Join (INNER Join) (rows=1)
```

For an equality join of two tables it is their rows under their own conditions joined by the key estimated to keep the fewest, as [Row Estimates]({% link _docs/performance/query-optimizer.md %}#row-estimates) describes; an outer join keeps at least the rows of its kept side. A join without a condition prints the product of its sides' rows. A join with a side that is not a table, or without an equality, prints none.

When a run of `INNER JOIN`s is joined in another order than written, the plan shows the joins as they run, and a line after `SELECT` names both orders:

```
SELECT
  Join order: s, u, t (written t, u, s)
```

## Use Cases

### Query Optimization

Use EXPLAIN to understand query behavior:

```sql
-- Check if index is being used
EXPLAIN SELECT * FROM orders WHERE customer_id = 100;

-- If showing Seq Scan, consider adding an index
CREATE INDEX idx_customer ON orders(customer_id);

-- Verify index is now used
EXPLAIN SELECT * FROM orders WHERE customer_id = 100;
```

### Performance Debugging

Use EXPLAIN ANALYZE to find slow operations:

```sql
-- Find where time is spent
EXPLAIN ANALYZE SELECT o.*, c.name
FROM orders o
JOIN customers c ON o.customer_id = c.id
WHERE o.amount > 1000;
```

Look for:
- A long actual time
- A join estimate (`rows=` on a join line) far from the rows returned

### Index Effectiveness

Compare plans with and without indexes:

```sql
-- Without index
EXPLAIN ANALYZE SELECT * FROM products WHERE category = 'Electronics';

-- Add index
CREATE INDEX idx_category ON products(category);

-- With index
EXPLAIN ANALYZE SELECT * FROM products WHERE category = 'Electronics';
```

## Best Practices

1. **Use EXPLAIN first**: Check plan before running expensive queries
2. **Use EXPLAIN ANALYZE for optimization**: Get actual numbers for tuning
3. **Check for Seq Scan on large tables**: Consider adding indexes
4. **Verify index usage**: Ensure expected indexes are being used
5. **Update statistics**: Run ANALYZE after significant data changes

## Limitations

- EXPLAIN shows the planned execution, not necessarily the exact runtime behavior
- Cost values are relative, not absolute time measurements
- Some runtime optimizations may not appear in the plan
