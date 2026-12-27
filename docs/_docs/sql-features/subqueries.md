---
layout: doc
title: Subqueries
category: SQL Features
order: 3
---

# Subqueries in Stoolap

Stoolap supports both correlated and non-correlated subqueries in SQL statements, allowing you to use the results of one query within another query. This enables complex data operations and filtering based on dynamic conditions.

## Supported Subquery Types

### EXISTS/NOT EXISTS Subqueries

The EXISTS operator returns true if the subquery returns at least one row, and false otherwise. NOT EXISTS returns the opposite.

#### Basic Syntax

```sql
-- Check if any orders exist
SELECT * FROM customers
WHERE EXISTS (
    SELECT 1 FROM orders
);

-- Check if no high-value orders exist
SELECT * FROM products
WHERE NOT EXISTS (
    SELECT 1 FROM orders WHERE amount > 1000
);

-- DELETE when any discontinued items exist
DELETE FROM promotions
WHERE EXISTS (
    SELECT 1 FROM discontinued_items
);

-- UPDATE when no pending orders exist
UPDATE products
SET in_stock = true
WHERE NOT EXISTS (
    SELECT 1 FROM orders WHERE status = 'pending'
);
```

#### EXISTS Optimization

- EXISTS stops scanning as soon as it finds the first matching row
- The values of the SELECT list in the EXISTS subquery are not computed unless another clause reads them, so you can use `SELECT 1` or `SELECT *`. An EXISTS over a join, with its own `WITH` or with a window function can still compute items nothing reads, so one that fails there, such as `CAST('bad' AS INTEGER)`, is an error. Names in the unused list still bind, including names inside another subquery, with or without a `LIMIT`, in a grouped EXISTS too. An ungrouped EXISTS that selects its own rows can name an enclosing table or alias with `t.*`, at any depth, such as an EXISTS inside another subquery's `WHERE`, join or derived table: the star shows the same values on every row of one run, so a `DISTINCT`, `OFFSET` or `ORDER BY` position over it answers as over any constant. Binding those names does not compile or evaluate the unused expression
- EXISTS returns FALSE if the subquery returns no rows
- A row whose WHERE fails with an error does not decide EXISTS when another row passes: in a [prepared subquery](#prepared-subqueries), EXISTS is TRUE when a row passes, else the first error a row raised is the statement's error, else FALSE. The equalities that correlate the subquery with the outer row (`u.k = t.k`) choose the rows its WHERE is asked of, so a row with another key, or a NULL one, raises no error for this outer row

#### Common Use Cases

```sql
-- Check if any high-value orders exist
SELECT 'High value orders exist' as status
WHERE EXISTS (SELECT 1 FROM orders WHERE amount > 1000);

-- Find all products when no returns exist
SELECT * FROM products
WHERE NOT EXISTS (SELECT 1 FROM returns);

-- Delete temporary data when processing is complete
DELETE FROM temp_data
WHERE EXISTS (SELECT 1 FROM job_status WHERE status = 'completed');
```

### IN Subqueries

The IN subquery allows you to filter rows based on values returned by another query.

#### Basic Syntax

```sql
-- Select rows where a column matches values from a subquery
SELECT * FROM orders 
WHERE customer_id IN (
    SELECT id FROM customers WHERE country = 'USA'
);

-- Delete rows based on subquery results
DELETE FROM orders 
WHERE customer_id IN (
    SELECT id FROM customers WHERE total_spent > 1000
);

-- Update rows based on subquery results
UPDATE products 
SET discount = 0.15 
WHERE category IN (
    SELECT name FROM categories WHERE is_premium = true
);
```

#### NOT IN Subqueries

You can also use NOT IN to exclude rows that match the subquery results:

```sql
-- Find customers who haven't placed any orders
SELECT * FROM customers 
WHERE id NOT IN (
    SELECT DISTINCT customer_id FROM orders
);

-- Delete inactive users
DELETE FROM users 
WHERE id NOT IN (
    SELECT user_id FROM login_history 
    WHERE login_date > DATE_SUB(NOW(), 30, 'day')
);
```

### Scalar Subqueries

Scalar subqueries return a single value and can be used in:
- WHERE clauses with comparison operators
- SELECT expressions to compute values

#### Basic Syntax

```sql
-- Compare with aggregate functions
SELECT * FROM products 
WHERE price > (SELECT AVG(price) FROM products);

-- Use in SELECT expressions
SELECT name, price, 
       (SELECT AVG(price) FROM products) as avg_price
FROM products;

DELETE FROM orders 
WHERE amount < (SELECT MIN(amount) FROM orders WHERE status = 'completed');

UPDATE employees 
SET bonus = 1000 
WHERE sales > (SELECT AVG(sales) FROM employees WHERE department = 'Sales');
```

#### Comparison Operators

Scalar subqueries work with all standard comparison operators:
- `=` (equal)
- `!=` or `<>` (not equal)  
- `>` (greater than)
- `<` (less than)
- `>=` (greater than or equal)
- `<=` (less than or equal)

#### NULL Handling

When a scalar subquery returns no rows, it evaluates to NULL:

```sql
-- This returns no rows because NULL comparisons are always false
SELECT * FROM products 
WHERE price > (SELECT MAX(price) FROM products WHERE category = 'NonExistent');

-- Use COALESCE to handle NULL results
SELECT * FROM products 
WHERE price > COALESCE((SELECT MAX(price) FROM products WHERE category = 'Books'), 0);
```

### ANY/SOME and ALL Subqueries

Use ANY (or SOME) and ALL to compare a value against all values returned by a subquery.

#### ANY/SOME

Returns true if the comparison is true for at least one value returned by the subquery. SOME is a synonym for ANY.

```sql
-- Find products more expensive than at least one electronics product
SELECT * FROM products
WHERE price > ANY (SELECT price FROM products WHERE category = 'Electronics');

-- Find employees earning more than some manager
SELECT * FROM employees
WHERE salary > SOME (SELECT salary FROM employees WHERE role = 'Manager');
```

#### ALL

Returns true if the comparison is true for all values returned by the subquery.

```sql
-- Find products more expensive than all books
SELECT * FROM products
WHERE price > ALL (SELECT price FROM products WHERE category = 'Books');

-- Find the highest paid employee in each department
SELECT * FROM employees e
WHERE salary >= ALL (SELECT salary FROM employees WHERE department = e.department);
```

#### Comparison Operators with ANY/ALL

Both ANY and ALL work with all comparison operators:

```sql
-- Equal to any value (equivalent to IN)
WHERE value = ANY (SELECT ...)

-- Not equal to all values (equivalent to NOT IN)
WHERE value <> ALL (SELECT ...)

-- Greater than at least one value
WHERE value > ANY (SELECT ...)

-- Greater than all values
WHERE value > ALL (SELECT ...)
```

ANY, SOME and ALL take only a comparison operator: `=`, `<>` (or `!=`), `<`, `<=`, `>` and `>=`. Any other operator before them fails the statement before it runs, wherever it stands: `a + ANY (SELECT 1)` raises `ANY takes a comparison operator (=, <>, <, <=, >, >=), not +`.

The value on the left of `IN`, `ANY` or `ALL` may be a `SELECT` alias in a `WHERE` or a `HAVING`, and an aggregate in a statement with a `GROUP BY`, such as `HAVING COUNT(*) IN (SELECT n FROM limits)`.

#### Error Handling

Scalar subqueries must return at most one row. If multiple rows are returned, an error occurs:

```sql
-- Error: Subquery returns more than one row
SELECT * FROM products
WHERE price > (SELECT price FROM products WHERE category = 'Electronics');
-- Use aggregate functions to ensure single value
SELECT * FROM products
WHERE price > (SELECT MAX(price) FROM products WHERE category = 'Electronics');
```

#### Queries without FROM

A statement or a subquery without FROM reads one row that has no columns. Its WHERE, GROUP BY, HAVING and aggregates apply to that row as they would to a table holding it, and a bare name in a subquery refers to the enclosing query. A statement without FROM holding a subquery is prepared as a statement over one table is, by the rules below: an uncorrelated subquery in its SELECT list is read once before its WHERE, so it raises its error even when the WHERE keeps the row out:

```sql
-- 0: the WHERE keeps the row out, and an aggregate without GROUP BY answers one row
SELECT COUNT(*) WHERE (SELECT MAX(price) FROM products) > 1000000;

-- no row
SELECT 1 WHERE (SELECT MAX(price) FROM products) > 1000000;

-- an error when products has more than one row, though the WHERE is false
SELECT (SELECT price FROM products) WHERE FALSE;

-- 2, for each row of t
SELECT * FROM t WHERE a = (SELECT 2);

-- TRUE where a > 1: the one row passes HAVING only there
SELECT * FROM t WHERE EXISTS (SELECT 1 HAVING t.a > 1);

-- TRUE for every row: an aggregate without GROUP BY answers one row
SELECT * FROM t WHERE EXISTS (SELECT COUNT(*) WHERE t.a > 5);

-- reads t.a
SELECT * FROM t WHERE a = (SELECT a);
```

### Correlated Subqueries

Correlated subqueries reference columns from the outer query, allowing row-by-row evaluation. The subquery is re-executed for each row of the outer query.

#### Basic Syntax

```sql
-- Find employees earning above their department average
SELECT name, department, salary
FROM employees e1
WHERE salary > (
    SELECT AVG(salary)
    FROM employees e2
    WHERE e2.department = e1.department
);

-- Find products priced above category average
SELECT p1.name, p1.category, p1.price
FROM products p1
WHERE p1.price > (
    SELECT AVG(p2.price)
    FROM products p2
    WHERE p2.category = p1.category
);
```

#### Correlated EXISTS

EXISTS with correlation is powerful for checking related records:

```sql
-- Find customers who have placed orders over $100
SELECT * FROM customers c
WHERE EXISTS (
    SELECT 1 FROM orders o
    WHERE o.customer_id = c.id AND o.amount > 100
);

-- Find products that have never been ordered
SELECT * FROM products p
WHERE NOT EXISTS (
    SELECT 1 FROM order_items oi
    WHERE oi.product_id = p.id
);
```

#### Correlated Scalar Subqueries in SELECT

Use correlated subqueries to compute per-row values:

```sql
-- Get each customer's maximum order amount
SELECT
    c.name,
    c.email,
    (SELECT MAX(amount) FROM orders o WHERE o.customer_id = c.id) as max_order
FROM customers c;

-- Get each product's order count
SELECT
    p.name,
    p.price,
    (SELECT COUNT(*) FROM order_items oi WHERE oi.product_id = p.id) as times_ordered
FROM products p;
```

#### Correlated IN Subqueries

```sql
-- Find customers in the same city as VIP customers
SELECT * FROM customers c1
WHERE c1.city IN (
    SELECT c2.city FROM customers c2 WHERE c2.status = 'VIP'
);
```

#### Correlated VALUES and Table Functions

A `VALUES` list or a table function in a subquery's FROM may read the outer row's columns, as a derived table there may. It is read again for each outer row:

```sql
-- The larger of two columns, and a running total up to a column's value
SELECT id,
    (SELECT MAX(v) FROM (VALUES (t.a), (t.b)) x(v)) AS larger,
    (SELECT SUM(value) FROM generate_series(1, t.n)) AS total
FROM t;
```

A `VALUES` row or a table function argument may hold a subquery of its own, in a statement's FROM or in a subquery's. It reads no row of the query whose FROM holds it, so it is read once per execution, or once for each outer row when it reads an outer column:

```sql
SELECT * FROM (VALUES ('largest', (SELECT MAX(amount) FROM orders)),
                      ('smallest', (SELECT MIN(amount) FROM orders))) AS s(label, amount);
SELECT value FROM generate_series(1, (SELECT COUNT(*) FROM customers));
```

This holds where the `VALUES` list or the table function is one side of a join, too:

```sql
SELECT o.id, t.target
FROM orders o
JOIN (VALUES ((SELECT MAX(amount) FROM orders))) AS t(target) ON o.amount = t.target;
SELECT c.id, g.value
FROM customers c
LEFT JOIN generate_series(1, (SELECT COUNT(*) FROM regions)) AS g ON g.value = c.region_id;
```

### Derived Tables (Subqueries in FROM)

Subqueries in the FROM clause create temporary result sets called derived tables:

```sql
-- Use a derived table to pre-filter data
SELECT * FROM (
    SELECT id, name, price
    FROM products
    WHERE price > 100
) AS expensive_products
WHERE name LIKE '%Pro%';

-- Aggregate then join
SELECT c.name, order_summary.total_orders, order_summary.total_spent
FROM customers c
JOIN (
    SELECT customer_id, COUNT(*) as total_orders, SUM(amount) as total_spent
    FROM orders
    GROUP BY customer_id
) AS order_summary ON c.id = order_summary.customer_id;
```

A derived table's rows are read as the outer query needs them, as a view's are. In an outer query that only filters and projects them, with no subquery, aggregate, window function, DISTINCT or set operation, a LIMIT without ORDER BY stops reading once it has its rows, so a row past it is never computed, and a value that would fail in that row raises no error. Other queries may read every row first.

A derived table that reads one table, selects only its columns and at most filters them, such as `SELECT COUNT(*), SUM(c) FROM (SELECT v AS c FROM ev WHERE v >= 0) q`, is read as the table itself when neither WHERE can raise an error and the outer one compares columns only with values of their type, so the query takes the indexes and aggregate paths it takes over the table, with the same answer and column names; [EXPLAIN]({% link _docs/sql-features/explain.md %}#views-ctes-and-derived-tables) lists the conditions.

### Subqueries in UPDATE SET Clause

Scalar subqueries can be used in the SET clause of UPDATE statements:

```sql
-- Update salary to department average
UPDATE employees
SET salary = (SELECT AVG(salary) FROM employees WHERE department = 'Engineering')
WHERE department = 'Engineering' AND salary < 50000;

-- Update price based on category average
UPDATE products
SET price = (SELECT AVG(price) FROM products WHERE category = 'Electronics') * 1.1
WHERE id = 5;
```

### Subqueries in ON CONFLICT

A subquery in `ON CONFLICT ... DO UPDATE SET`, in its `WHERE`, or in `ON DUPLICATE KEY UPDATE` sees the tables as the statement found them, as a subquery in `VALUES` does. A value that reads neither the row met nor the `excluded` row is read once, before the statement writes a row; one that reads them is read for each conflict, and a bare column name in it is the row met's:

```sql
-- The highest score the table held before this statement
INSERT INTO scores VALUES (1, 0)
ON CONFLICT (id) DO UPDATE SET best = (SELECT MAX(best) FROM scores);

-- A lookup by the row that conflicted
INSERT INTO orders VALUES (7, 'B', 0)
ON CONFLICT (id) DO UPDATE SET price = (SELECT price FROM catalog WHERE catalog.code = excluded.code);
```

A value read for each conflict reads every table as the statement found it, the target too, directly or through a view, inside an explicit transaction as well: it sees the writes of earlier statements in the transaction, not the rows this statement has already written or the rows the foreign key actions of an earlier conflict changed.

### Subqueries in RETURNING

A subquery in the `RETURNING` of an `INSERT`, `UPDATE` or `DELETE` sees the tables as the statement found them, and a column of the target in it names the row returned: the row written, or for `DELETE` the row deleted. A value that reads no row returned is read once, before the statement writes a row; one that reads it is read for each row returned:

```sql
-- The category's name for each product the statement changed
UPDATE products SET price = price * 1.1 WHERE category_id = 3
RETURNING id, (SELECT name FROM categories WHERE categories.id = products.category_id);

-- How many orders the table held before this statement
DELETE FROM orders WHERE created < '2024-01-01'
RETURNING id, (SELECT COUNT(*) FROM orders);
```

A subquery that reads the target table reads it as the statement found it, so for an `UPDATE` it returns a row's old values, inside an explicit transaction too. A child table the statement's `CASCADE` or `SET NULL` actions write is read as the statement found it as well:

```sql
-- children references parents(id) ON DELETE CASCADE; parent 1 has 2 children
DELETE FROM parents WHERE id = 1
RETURNING id, (SELECT COUNT(*) FROM children WHERE children.parent_id = parents.id);
-- Returns (1, 2); the cascade removes the 2 children
```

### Subqueries in LIMIT and OFFSET

A subquery in `LIMIT` or `OFFSET` is read once, before the query reads a row, under the same snapshot as the query. Its value counts as the same value written as a literal: a whole number of zero or more, and anything else, NULL included (a subquery with no row is NULL), is an error. It reads no row of the query, or of an enclosing one:

```sql
-- As many products as there are featured categories
SELECT * FROM products ORDER BY price DESC
LIMIT (SELECT COUNT(*) FROM categories WHERE featured = true);

-- Error: LIMIT must be an integer (the subquery's MAX over no row is NULL)
SELECT * FROM products LIMIT (SELECT MAX(id) FROM categories WHERE 1 = 0);
```

A subquery block that runs once for each row of its enclosing query, because its `WHERE` reads that row, may hold a `LIMIT` or `OFFSET` subquery as well: that subquery reads no row, of the block or of an enclosing query, so `(SELECT x FROM u WHERE u.k = t.k ORDER BY x LIMIT (SELECT COUNT(*) FROM v))` cuts each row's answer by the one count. Such a subquery reading `t.k` is an error, `unknown table or alias 't'`, and so is a `LIMIT` or `OFFSET` naming a column. In a statement outside the prepared rules described below, a block run for each row holding a `LIMIT` or `OFFSET` subquery is still an error. A `LIMIT` or `OFFSET` subquery may read a CTE of the statement's `WITH`, which comes before a table of its name.

## How Subqueries Work

Stoolap processes subqueries differently based on their type:

### Non-Correlated Subqueries

For non-correlated subqueries, Stoolap uses a two-phase approach:

1. **Evaluation Phase**: The subquery is executed first and its results are collected
2. **Substitution Phase**: The subquery is replaced with its results before the main query executes

This approach ensures that subqueries are properly evaluated before being used in the main query's WHERE clause. Non-correlated subqueries are executed only once.

### Correlated Subqueries

For correlated subqueries (those that reference the outer query):

1. **Outer Row Processing**: For each row in the outer query
2. **Subquery Execution**: The subquery is executed with the current outer row's values substituted
3. **Result Application**: The subquery result is used to filter or compute values for that outer row

This means correlated subqueries may be executed multiple times (once per outer row), so they can be slower for large datasets. Consider using JOINs for better performance when possible.

### Prepared Subqueries

A SELECT of one shape is prepared once per cached plan instead of rebuilt for every outer row. The shape:

- `FROM` one table, view or CTE of the statement's `WITH` (not a join, no `AS OF`), one derived table, one `VALUES` list, or one table function such as `generate_series`, whose values may hold subqueries of the forms below, and a `WHERE`, a SELECT list or an `ORDER BY` that holds at least one scalar subquery, `EXISTS`, `NOT EXISTS`, `IN (subquery)`, `NOT IN (subquery)`, or a comparison with `ANY`, `SOME` or `ALL`, with one value or a row of values, such as `(a, b) IN (SELECT x, y FROM u)`, on the left
- no `DISTINCT ON`, `GROUP BY`, `HAVING` or window functions; a `WITH` runs its CTEs first, as statements of their own; a `DISTINCT` and a set operation run over the rows the statement gives, as for any statement: the first `SELECT` of a `UNION`, `INTERSECT` or `EXCEPT` is prepared as a statement of its own, the other ones each by themselves, and the `ORDER BY`, `DISTINCT ON`, `LIMIT` and `OFFSET` belong to the whole set operation, a `DISTINCT ON` key reading a column of its rows, by a name, a position or the item of the first `SELECT` it repeats; when its `ORDER BY` holds a subquery, its rows are read as a derived table and ordered over it, so a key and a subquery in it read the set operation's columns by their names, never a column of a branch's table, and a key written as an aliased item or an aggregate of the first `SELECT`, such as `RANDOM()` beside `RANDOM() AS r`, reads that item's column, as it does without a subquery, and `EXPLAIN` shows that statement, a `SELECT *` over the set operation; a `DISTINCT` reads every row the statement gives before a `LIMIT` counts them; no aggregate in the SELECT list or `ORDER BY`; an `ORDER BY` or `DISTINCT ON` key, and a subquery in it at any depth, reads a SELECT alias by its bare name where no table of the statement or of a subquery has a column of that name, as the item's value computed once for the row, so a volatile item such as `RANDOM() AS z` is read as the row returns it; a qualified name such as `t.z` never reads an alias; `LIMIT` and `OFFSET` as any expression that reads no column, such as `LIMIT ? + 1` or `LIMIT (SELECT COUNT(*) FROM u)`, each read once per execution before the statement reads a row
- each subquery reads one table, one view, one CTE (of a `WITH` around the statement, of the statement's own `WITH` or of the subquery's own), one `VALUES` list or table function, which runs as a statement of its own when its values read a column or hold a subquery, one derived table, or a join of these, with an optional `WHERE`. A subquery over a join runs as a statement of its own: for each row it is asked of when it reads the enclosing query, in its `ON` or anywhere else, and once per execution when it reads none. Its names and grouping are checked when the statement is prepared, as any subquery's are, except a window function and a bare column name that two of its sources have, which are checked when it runs. A derived table may hold any clause; every `FROM` in it, its subqueries' too, is one table, view, CTE, `VALUES` list, table function, derived table or a join of these (no `AS OF`), its own `WITH`, when it has one, holds CTEs of these forms, and no `LIMIT` or `OFFSET` in it names a column; it may hold further subqueries of these forms, up to 32 scopes in one chain. A subquery holding a set operation (`UNION`, `INTERSECT`, `EXCEPT`), `ROLLUP`, `CUBE`, `GROUPING SETS` or a `WINDOW` clause, or a `DISTINCT` that something counts the rows of (a scalar subquery, a row compared with one, a `LIMIT` or an `OFFSET`), runs as a statement of its own, for each row it is asked of when it reads the enclosing query and once per execution when it reads none, and answers as that statement run alone does, its `ORDER BY` placing NULLs as any statement's does. A `DISTINCT` in an `IN`, `ANY`, `ALL` or `EXISTS` subquery that nothing counts changes no answer, so the subquery is read as it is without it. A subquery with its own `WITH` runs as a statement of its own, as described above, and so does a derived table with one. It may hold an `ORDER BY` of expressions and positions, a position sorting by the value of the SELECT item it names as a SELECT alias does, and a `LIMIT` and `OFFSET` that name no column; a position past the items is an error. One that aggregates and holds an `ORDER BY`, `DISTINCT ON`, `LIMIT` or `OFFSET`, one whose `LIMIT` or `OFFSET` reads a subquery or calls a function that draws a value per call, one whose `ORDER BY` or `DISTINCT ON` key reads a volatile SELECT alias or holds a subquery, and one whose `DISTINCT ON` key is a position, runs as a statement of its own, as described above, and an `EXISTS` subquery among them runs without computing its SELECT list or its `ORDER BY`, both still checked when the statement is prepared, its `DISTINCT ON` keys computed as they choose its rows; one that aggregates and holds an `ORDER BY` whose keys, SELECT list, `HAVING` or `GROUP BY` hold a subquery, and one with a `DISTINCT ON` position over a `*`, runs as written instead. A subquery that runs as a statement computes its `ORDER BY` as that statement run alone does, even where no `LIMIT`, `OFFSET` or `DISTINCT ON` reads it, unless it is an `EXISTS` subquery that runs without it. Inside it, a qualified name `u.z` reads only the column `z` of `u`, never a SELECT alias, so it is an error where `u` has no such column. A scalar subquery and the subquery of an `IN`, `ANY` or `ALL` select one expression, or as many as the row it is compared with holds, as in `(a, b) = (SELECT x, y FROM u WHERE u.id = t.id)` or `(a, b) IN (SELECT x, y FROM u)`; a `*` or `u.*` stands for its source's columns, which count as written ones; a `*` over a join stands for every column of its sides, so `(SELECT * FROM a JOIN b ON ...)` in a scalar subquery is an error even when it returns no row, and over a `NATURAL` or `USING` join it shows each merged column once (a `*` in a subquery that runs as a statement of its own is not prepared); another number of values is an error, `a subquery selects 2 values where its place takes 1`, never a value read from part of the row; an `EXISTS` subquery may select anything, and its SELECT list is never evaluated unless it reads a join, whose statement computes its SELECT list as it reads its rows, so an error there is raised
- a subquery may aggregate: aggregate calls in its SELECT list and `HAVING`, with `DISTINCT`, `FILTER` or `ORDER BY` and any argument after the first a literal, and a `GROUP BY` of columns, expressions, SELECT aliases or positions; one with `ROLLUP`, `CUBE` or `GROUPING SETS` runs as a statement of its own, as described above. A name in its `HAVING` reads a SELECT alias as any grouped statement's `HAVING` does: the first item of that name, ahead of a column the `GROUP BY` does not name. One whose `SELECT` list, `HAVING` or `GROUP BY` holds a further subquery, such as `(SELECT MAX(v + (SELECT MIN(v) FROM u)) FROM u WHERE u.k = t.k)`, runs as a statement of its own, as described above
- the expressions are columns, literals, `INTERVAL` literals among them, parameters, every unary and binary operator (arithmetic, comparisons, `AND`, `OR`, `XOR`, `NOT`, `||`, `IS`, `IS [NOT] DISTINCT FROM`, the bitwise operators, the JSON and vector operators), `BETWEEN`, `IN (list)`, `LIKE`, `ILIKE`, `GLOB`, `REGEXP` and their `NOT` forms, `CASE`, `CAST`, scalar function calls, and rows such as `(a, b)` compared with a row or `IN` a list of rows

`EXPLAIN` shows `Prepared: yes` for such a statement, or `Prepared: no (reason)` for a WHERE, SELECT list or `ORDER BY` with a subquery that does not fit.

The first-use rules below describe row-by-row evaluation. A join side reads a subquery when its first row needs it, inside the call that runs the join. A top-level `AND` term that asks a subquery stays after an earlier volatile term when the join splits the `WHERE` across its sides. The index and scan shortcuts below still apply. A prepared `SELECT` over one source that hands its rows on as it reads them, and that does not leave its sets to its result as described [below](#sets-read-by-an-open-result), first reads, inside the call that runs it, up to the row by which every uncorrelated `IN`, `ANY` or `ALL` set its `WHERE` asks was needed and read, and hands the rows after it on as they are read. When no row needs one of the sets, it reads every row inside the call; a set kept from an earlier execution over unchanged tables counts as read. A prepared `SELECT` without `DISTINCT`, `LIMIT` or `ORDER BY` and with a positive `OFFSET` uses this streaming path only as the statement itself, or the one an `EXPLAIN ANALYZE` runs. It reads every row its `WHERE` passes before computing an item or handing a row on when it is a subquery, a derived table, a view, a CTE, or the query of a `CREATE TABLE ... AS` or an `INSERT`, when its `WHERE` still needs an unread set, and when a `SELECT` item calls a volatile function such as `RANDOM()`.

For a prepared statement:

- every value a subquery reads from an enclosing query becomes a parameter of the subquery, so the subquery's own comparisons narrow its scan, through its primary key or an index
- a name resolves to the nearest scope that has it: a qualified name `q.c` to the nearest query whose table or alias is `q`, an unqualified name to the subquery's own table first and then to each enclosing query outward. The same holds inside a subquery's derived table: in `EXISTS (SELECT 1 FROM (SELECT x FROM u WHERE x = a) AS q)` the `a` that `u` does not have is the enclosing query's, and a name the derived table's own SELECT list gives as an alias is its own in its other clauses. A source inside it has the column names its SELECT list gives, by the rule under [SELECT]({% link _docs/sql-commands/sql-commands.md %}), and a view the names recorded when it was created, so a name none of its columns has reads an enclosing query
- a qualifier that names no scope is an error, as is a column its table does not have, and a named parameter the statement is given no value for. The qualifier rule is the one every statement follows, described under [SELECT]({% link _docs/sql-commands/sql-commands.md %})
- a value compared with a column, or tested against one with `IS [NOT] DISTINCT FROM`, is read as the column's type, the way an index or table scan reads it, whether or not the scan takes the comparison: `b = 'true'` matches a `TRUE` row of a `BOOLEAN` column and `s = TRUE` matches `'true'` in a `TEXT` one. A `TEXT` that is no number against a number column, and a number against a `TEXT` column, stay as they are and compare by the numeric rules above. A number against a `BOOLEAN` or `TIMESTAMP` column, and a `BOOLEAN` against a number column, stay as they are too: the two never compare equal, and their ordering is unknown. A `JSON` or `VECTOR` comparison is never handed to the scan
- a view or a derived table runs its own query once per execution, under the statement's snapshot, and the statement's `WHERE` is asked of each row it returns. A view is read as it is defined when the statement runs, so a view dropped and created again with another query answers from the new one. A `VALUES` list's values are evaluated once per execution the same way, a parameter among them taking the execution's value, and a subquery among them read under the statement's snapshot before any of its rows; so are the arguments of a table function in the statement's own `FROM`. A CTE's rows are the ones its `WITH` gave it, run under the same snapshot as the statement's subqueries. That table function generates only the range the `WHERE`'s constant comparisons on its column allow; a subquery's own table function is described below. Their columns have no column type, so a value compared with one is not read as a column's type: it compares by the rules above as it stands. A view, a derived table, a `VALUES` list or a CTE may return two columns with one name: `*` returns each by its position, and a reference to that name, qualified or not, in the statement or in one of its subqueries, is an error (`column reference 'x' is ambiguous`), a `GROUP BY`, a `HAVING` and an aggregate's argument included
- a subquery that reads no enclosing query runs at most once per execution, and only when a row needs it: a `CASE` arm or the right side of an `OR` that no row reaches does not run it. A subquery compared directly with a column in a top-level `AND` of the statement runs once before the scan, so the scan can use the column's index. So does one a column is tested against with `IN`, `NOT IN`, `ANY` or `ALL` in a top-level `AND`: the scan tests its rows against the members, and an error a member raised still belongs to the row that needs the answer
- a subquery in the SELECT list or the `ORDER BY` is asked of each row the statement returns, a correlated one reading that row: one in a SELECT item is asked only of the rows `LIMIT` and `OFFSET` keep, after the `ORDER BY` chose them, unless an `ORDER BY` key reads that item; one in an `ORDER BY` key is asked of every row the sort reads. Every other computed SELECT item of such a statement is computed for those rows too, so an expression that fails on a row the `LIMIT` drops raises no error. One that reads no enclosing query is read once before the statement reads a row, so it raises its error even when no row is returned. A SELECT item holding a subquery is named as any computed item is, as it is written, such as `(SELECT MAX(x) FROM u)`, unless it carries an alias
- a correlated subquery that reads only a scope farther out than its immediate caller may share its answer across that caller's rows for the same outer row. It runs for each call instead if a call computes a volatile function, in it or in a nested block, with or without `LIMIT` or `OFFSET`. This applies to scalar, `EXISTS` and membership subqueries; a subquery that reads no enclosing query still runs at most once per execution, so a volatile function in it does not prevent sharing around it. Neither does one in the arguments of the table function a subquery reads as its only source, when they read no enclosing query and hold no subquery, as they are evaluated once per execution. That holds unless `EXPLAIN` shows the subquery `over a statement`, as a grouped one with an `ORDER BY`, `LIMIT` or `OFFSET` is: a correlated one then runs for each call and evaluates the arguments each time. Nor does one in what the subquery does not compute: the unused SELECT items of an `EXISTS` that selects its own rows, its sort keys, its `DISTINCT ON` keys without a `LIMIT` or `OFFSET`, and the sort keys of another subquery without a `LIMIT`, `OFFSET` or `DISTINCT ON`. An item that another clause reads can still prevent it
- an `EXISTS` that reads its enclosing query only through equalities `own column = enclosing column`, each pair of one type among `INTEGER`, `TEXT`, `BOOLEAN` and `TIMESTAMP` or an enclosing column without a declared type (one of a derived table, a view, a CTE, a `VALUES` list or a join), and calls no volatile function, may read its table once per execution, grouped by those columns, and answer each outer row by one lookup; an enclosing value of another type than its own column's is answered by running the subquery for that row. It does so unless an index on its column serves a probe per outer row more cheaply: for a `LIMIT` of at most 500 or for few outer rows, when its `WHERE` holds nothing besides the equalities. Both give the same answer
- such an `EXISTS` with one equality in a top-level `AND` of the statement reads its table before the scan, and the statement reads only the rows whose column holds one of its keys, through the primary key, an index, or without a `LIMIT` the table's own candidates
- the values of `x IN (subquery)`, `x op ANY (subquery)` and `x op ALL (subquery)` are read as `x`'s column type when `x` is a column, as a value compared with a column is. A subquery that reads no enclosing query reads its values once per execution; a correlated `IN` that meets the rule for `EXISTS` above groups its values by key the same way; any other is run for each row, stopping at the first value that settles the answer
- a column `IN` an uncorrelated subquery in a top-level `AND` of the statement reads the subquery before the scan, and the statement reads only the rows holding one of its values, as for `EXISTS`, when the column's type reads them: a `TEXT` column is not looked up for number values. A `NOT IN` on the primary key reads the keys the values leave out when no value is NULL, and no row at all when one is
- a subquery that aggregates feeds each row its `WHERE` passes to its group, then answers from its groups: a scalar one gives the value of the one group `HAVING` passes, NULL for none, and an error for more than one. One that reads its enclosing query only through equalities as for `EXISTS` above, the rest of it reading no enclosing value, may read its table once per execution, grouped by those columns and its `GROUP BY` items, and answer each outer row by one lookup; a key without rows answers as no rows do, so `COUNT(*)` gives 0. One that reads no enclosing query and holds no subquery runs once per execution as a query of its own, so it takes the same aggregate paths as that query, such as an index for `MIN` or `MAX`
- a subquery with a `LIMIT` or `OFFSET` answers from the rows its `WHERE` passes, in the order of its `ORDER BY`, rows equal on every key in the order they were read, past `OFFSET` and up to `LIMIT`: `(SELECT x FROM u WHERE u.k = t.id ORDER BY x DESC NULLS LAST LIMIT 1)` gives the largest `x` of the outer row's key, and with `LIMIT 2` it fails as any scalar subquery of two rows does. A key binds as a statement's `ORDER BY` does: a bare name that is the SELECT alias, or the SELECT expression as written, sorts by the value the subquery answers with, computed once per row, and inside an expression a column of the subquery's table comes before an alias of its name. An `ORDER BY` key may read the enclosing query. An error a row it reads raises is the outer row's error, and it is never grouped by key as described above. An `EXISTS` stops at the first row past its `OFFSET`, and a table function read with no `WHERE` or `ORDER BY` generates only the rows the `LIMIT` and `OFFSET` keep. An `ORDER BY` without a `LIMIT` or `OFFSET`, or in an `EXISTS`, changes no answer: its names are bound, so a column it names must exist, but its keys are not computed
- an error a row of an `EXISTS`, `IN`, `ANY` or `ALL` subquery raises is the statement's error only when no other row settles the answer: TRUE for `EXISTS`, `IN` and `ANY` once a row passes or a value matches, FALSE for `ALL` once a value compares FALSE. A row of another key, or of a NULL key, raises nothing for the outer row. A subquery that aggregates reads every row its `WHERE` passes, so an error one raises is the outer row's error, and the same holds for an error in a value it reads from an enclosing query
- a subquery over a view, a CTE, a `VALUES` list, a table function or a derived table that reads no enclosing query reads its rows once per execution, when a row first needs the subquery, under the statement's snapshot, so a source no row needs raises no error: a `CASE` arm or the right side of an `OR` that no row reaches reads nothing. A view is read as it is defined when the statement runs. A table function generates only the range the subquery's comparisons of its column with values that read no column allow, and nothing when a condition that reads no column is FALSE or NULL. Their columns have no column type, as above, so the subquery's comparisons do not narrow its read and it is never grouped by key as described above: a correlated one is asked of its rows for each outer row. A subquery whose derived table reads an enclosing query runs as a query of its own for each outer row, the values it reads from enclosing queries given as its parameters, so it takes the paths that query takes; as an `EXISTS` it asks only whether that query has a row, without its SELECT list
- the value of a scalar subquery, the answer of an `EXISTS` and the values of an `IN`, `ANY` or `ALL` read once per execution are kept for the next execution of the same statement with the same parameters, until a write to one of the tables they read; not inside a transaction, and not for a subquery that reads a view, a CTE, a derived table, a `VALUES` list or a table function

A subquery over a table function can narrow the range with a comparison between its first column and a value from an enclosing query for each call. With a `LIMIT`, or an `OFFSET` in `EXISTS`, the subquery can stop generating rows once it has the rows it needs. An `ORDER BY` in `EXISTS` does not require reading the rest of the range. The calls of one execution whose range leaves the function's arguments as written read the same rows, also when the `WHERE` has a condition that reads no column of the table function, such as `t.x IS NOT NULL`; a call where such a condition is FALSE or NULL generates no row: a comparison such as `<>`, or one with a NULL or a text value, gives no range, and a function narrows only what it can, so `generate_series` with a step other than 1 or -1, of `FLOAT` or `TIMESTAMP` values, or under a range that moves neither end keeps its arguments, and such a call reads the rows the others generated. Each row is generated once, by the first call that reaches it, and later calls read the rows generated so far before generating more. A call whose range narrows the arguments generates its own rows. A function registered again with other columns after the statement was prepared fails the statement as a changed schema, also when a condition that reads no column is FALSE or NULL; a `LIMIT 0` opens no source, so it checks no columns. The table function's arguments are still evaluated once on first use when they do not read an enclosing row or run a subquery, unless `EXPLAIN` shows the subquery `over a statement`. `generate_series` checks its row cap before `EXISTS` can stop the scan. The range, or a `LIMIT` plus `OFFSET` that can be applied before filtering, can keep the series within the cap; an `OFFSET` alone cannot.

A scalar, nonvolatile `LIMIT` or `OFFSET` expression that reads neither a column nor a subquery uses the subquery's own row selection, just like a literal or a parameter. A count that contains a subquery or calls a function that draws a value per call stays on the statement path, where it may encounter a row error in a different order.

`LIMIT 0` with no `OFFSET` or an offset of zero needs no rows. A subquery that selects its own rows does not open its source or evaluate its `WHERE` or sort keys, though it still binds their names and checks the functions they call. The same holds when the only reason it runs as a statement is that a sort or `DISTINCT ON` key needs to reuse a volatile SELECT item. Other subqueries that run as statements evaluate these clauses as their statements do. A positive offset still counts rows, even with `LIMIT 0`.

Binding a clause also compiles it, so a constant pattern that is no regular expression fails the query even when no row is read. A `SELECT` item that holds a subquery is not a constant there: a `CASE` in the `WHERE` that reads it keeps all its branches, and a pattern in one of them is an error only when a row takes that branch. This query returns `false`:

```sql
SELECT EXISTS (
    SELECT RANDOM() AS q, EXISTS (SELECT 1) AS r
    FROM users
    WHERE name REGEXP CASE WHEN r IS NULL THEN '(' ELSE 'a' END
    ORDER BY q + 0
    LIMIT 0
);
```

An `IN`, `ANY` or `ALL` subquery over one table that reads columns of the query directly around it, with an explicit `OFFSET` selected by the subquery itself, and no `LIMIT`, `ORDER BY` or `DISTINCT`, checks the `WHERE` of every candidate before testing any member. A `WHERE` error can therefore fail the query even when a member would settle the comparison. This applies to an explicit `OFFSET 0` too; without an `OFFSET`, finding a decisive member can end the read earlier. Its `SELECT` value is then computed for one member at a time, as the comparison takes them, so a member after the one that settles it is never computed. With the same `OFFSET` spellings, a volatile membership subquery that reads a scope farther out also tests members one at a time rather than building a shared set. A scalar subquery over one table with such an `OFFSET` and no `LIMIT`, `ORDER BY`, `DISTINCT` or `DISTINCT ON` reads until two rows past the skipped ones pass its `WHERE` before computing its value.

An `UPDATE` or `DELETE` is prepared the same way when its `WHERE`, a `SET` value or its `RETURNING` holds a subquery and every expression and subquery in them fits the shape above; the statement's target table is the enclosing query of its subqueries. Its `SET` values may mix subqueries that read the target row with subqueries that do not, in one value or across several. A `SET` value that reads no column of the target row and holds no volatile call, such as `RANDOM()`, runs once per execution, before the statement reads a row.

Every subquery of an `UPDATE` or `DELETE`, the ones that read the target table included, sees the tables as the statement found them: a row the statement updates or deletes does not change what a subquery answers for the next row.

An `INSERT ... VALUES` is prepared the same way when a value holds a subquery and every value fits the shape above. Every value is read before the statement writes a row, so a subquery that reads the target table sees it as the statement found it, without the rows the statement inserts. A scalar subquery that answers more than one row fails the statement and writes no row.

A join of two sources, each a table not read `AS OF`, a view, a CTE, a derived table, a `VALUES` list or a table function, is prepared the same way when its `ON`, its `WHERE`, its `SELECT` list or its `ORDER BY` holds a subquery and every subquery fits the shape above. So is a join of more sources, `t JOIN u ON ... JOIN s ON ...`, whose first sources form a join of their own: that join is read once per execution as a whole, each of its sources' columns in turn, and a subquery in its `ON` runs as its own join's does; the `WHERE`'s conditions are asked of the rows the whole join gives. A `NATURAL` or `USING` join among its first sources is read as such a join at the top is: in `t LEFT JOIN u USING (id) JOIN s ON ...`, `t.id` and `u.id` are each their table's column, `u.id` NULL where `u` has no row, the bare `id` is the merged column, and a `*` shows it once, as in a join without a subquery. A grouped CTE that such a join reads once, under a `LIMIT`, is read only as far as the `LIMIT` needs, as it is for a join without a subquery. A side that is not a table is read once per execution, as a whole, and its conditions are asked of its rows; it is never read through an index. A subquery in the `ON`, in a condition that reads both tables, or a correlated one is asked of the pair of rows the join tests: its enclosing query is that pair. In such a join an unqualified name that both sources have, and that no `NATURAL` or `USING` join merges, is an error (`column reference 'x' is ambiguous`), in every clause and in its subqueries, and so is the bare name of a merged column that another source also has, other than a `SELECT` alias where a clause reads one, as in any join (see [JOIN Operations]({% link _docs/sql-features/join-operations.md %})). A condition on one table alone holding an uncorrelated subquery is asked of that table's rows as its scan reads them, by the rules above for one table: a value a column is compared with is read once before the join reads a row, so the scan can use the column's index. The rules above hold for the rest, so an uncorrelated subquery runs at most once per execution and only when a row needs it: one that no row reaches raises no error. A subquery in the `ON` of an outer join decides whether a pair matches, as the rest of the `ON` does. A subquery in the `SELECT` list or the `ORDER BY` is asked of each joined row the join returns, a correlated one reading that row; an uncorrelated one is read once before the join reads a row, so it raises its error even when the join returns no row. Whenever any clause of the join holds a subquery, its `SELECT` list, `ORDER BY` and `DISTINCT ON` are computed through the plan, and its keys read `SELECT` aliases as a statement over one table does. A join that is or holds a `NATURAL` or `USING` join is prepared the same way when its `SELECT` list or `ORDER BY` holds a subquery: the bare name of a merged column reads the merged column there and in the subqueries, unless another source has a column of that name, `t.id` and `u.id` read their own table's column, and a `*` shows the merged column once, as in a join without a subquery. Its keys read `SELECT` aliases as a statement over one table does; a join that groups its rows runs its `SELECT` list's and `HAVING`'s subqueries as a grouped statement does, below. `EXPLAIN` shows `Prepared: yes` for such a join, or `Prepared: no (reason)` for a join whose `ON`, `WHERE`, `SELECT` list or `ORDER BY` holds a subquery outside these rules. Such a join inside a view, inside a later branch of a set operation, inside a derived table, a derived join side, a CTE body or a member of a recursive CTE of a statement these rules prepare, inside the `SELECT` of an `INSERT ... SELECT` or a `CREATE TABLE ... AS SELECT`, inside a CTE body of an `UPDATE` or a `DELETE`, or run by `EXPLAIN ANALYZE`, is prepared the same way once and kept with the statement; inside the derived table or a CTE of any other statement, or a CTE body cut by the statement's `LIMIT`, it is refused with an error, as any other join whose subqueries no plan runs is. The sides and the subqueries read one snapshot of the tables.

A statement that groups its rows is prepared the same way when its `SELECT` list, its `HAVING`, its `GROUP BY`, its `DISTINCT ON`, its `ORDER BY` or, unless it reads a join, its `WHERE` holds a subquery and every subquery fits the shape above, and so does one whose `ORDER BY` or `DISTINCT ON` key holding a subquery names a `SELECT` alias of an item that holds a subquery, draws a new value each time, such as `RANDOM()`, or is a window function; its `WHERE` may hold subqueries too, and a `GROUP BY` alias or position counts as the item it names. Its rows may come from a table not read `AS OF`, a view, a CTE, a derived table, a `VALUES` list, a table function or a join, one that is or holds a `NATURAL` or `USING` join included, where the bare name of a merged column reads the merged column; it may use `ROLLUP`, `CUBE`, `GROUPING SETS` or `DISTINCT`, and it may be the first branch of a set operation, whose `ORDER BY`, `LIMIT` and `OFFSET` belong to the whole set operation. A join's `ON` and `WHERE` are asked of its rows as the paragraph above says, before they group. A subquery in a `GROUP BY` item is read for each row, so a group rolled up by `ROLLUP`, `CUBE` or `GROUPING SETS` reads NULL for that item, as for any other. A subquery in the `SELECT` list, the `HAVING`, a `DISTINCT ON` key or an `ORDER BY` key outside an aggregate call is asked of each group: a correlated one's enclosing query is the group's row, so it may read only the columns the `GROUP BY` names. An `ORDER BY` or `DISTINCT ON` key, and a subquery in it at any depth, reads a `SELECT` alias as a statement over one table does, its item computed over the group's row: `ORDER BY (SELECT COUNT(*) FROM u WHERE u.k <= z)` with `MAX(a) AS z` reads each group's `MAX(a)`. An alias of an item that computing again would not give, one holding a subquery, drawing a new value or a window function, reads the value the row returns instead: such a key is computed once the groups, and their windows, have their rows, so `RANDOM() AS r ... ORDER BY (SELECT 0) + r` sorts by the `r` each row shows, while a key that is `RANDOM()` itself draws a value of its own. A subquery in the `WHERE`, in a `GROUP BY` item, or in an aggregate call's arguments, `FILTER` or `ORDER BY` is asked of each row the statement reads, a correlated one reading that row, and only of a row that reaches it: a row the `WHERE` or a `FILTER` drops, or a `CASE` arm it does not take, raises no error from it. A `SELECT` item written as a `GROUP BY` item reads the group's value of that item. An uncorrelated subquery is read once before the statement reads a row, so it raises its error even when there is no row or group, and the statement reads its value like a parameter: an expression around it is computed for each row or group, and the statement takes the aggregate path it takes with that value written in its place. A `SELECT` item holding a subquery is named after the item as it is written, such as `(SELECT MAX(x) FROM u)`, unless it carries an alias. `EXPLAIN` shows `Prepared: yes` for such a statement, or `Prepared: no (reason)` for a grouped statement whose `SELECT` list, `HAVING`, `GROUP BY` or `ORDER BY` holds a subquery outside these rules. A `WHERE` subquery that reads no row is read once before the statement reads a row, and the scan takes its value as it takes a parameter, so a comparison of an indexed column with it can read through the index.

A statement with window functions is prepared the same way when its `SELECT` list holds a subquery, inside a window function or outside one, or its `DISTINCT ON` or `ORDER BY` does, and every subquery fits the shape above, unless a window function names a window of a `WINDOW` clause. A window function may stand on the left of `IN`, `NOT IN`, `ANY` or `ALL` over a subquery, alone, inside an expression or in a row: the test reads the window's value for the row, as `ROW_NUMBER() OVER (ORDER BY id) IN (SELECT x FROM m)`. One that does not group is prepared for a subquery in its `WHERE` alone too, unless it reads a join. Its rows may come from the sources a grouped statement reads. Over a join that is or holds a `NATURAL` or `USING` join, a statement that does not group may select a star: a `*` shows each merged column once and `t.*` shows the columns of `t`, its merged one included, as the join's output does. In a statement that does not group, a subquery is asked of each row the statement reads, a correlated one reading that row, before the window functions run over the rows; one in a window function's argument, `FILTER`, `PARTITION BY` or `ORDER BY` gives that function's value for the row. An `ORDER BY` key holding a subquery is asked of each row too, and a `SELECT` alias it reads, at any depth, reads the value that row shows, a window function's or a `RANDOM()` item's included: such a key is computed once the windows ran, so `ROW_NUMBER() OVER (ORDER BY id) AS r ... ORDER BY (SELECT r)` sorts by `r`. A window function in such a key, grouped or not, outside its subqueries, runs as a `SELECT` item does and the key reads its value the same way: `ORDER BY (SELECT MIN(x) FROM u) + RANK() OVER (ORDER BY id)`. In a statement that groups, the window functions run over the groups, and a subquery is asked of each row or each group as for a grouped statement above. A subquery in the offset of `LAG` or `LEAD`, in the n of `NTH_VALUE` or in an aggregate call's argument after the first is asked where the call reads that argument, at each row, and one in the argument of `NTILE` at the first row of each partition, a correlated one reading that row; NTH_VALUE reads its n only for a frame that has a row, so `NTH_VALUE(x, CASE WHEN ABS(?) IN (SELECT k FROM u) THEN 1 END)` computes `ABS(?)` only there. A subquery in a frame offset runs once for the statement, since the window reads one value for the whole call; one there that reads the row is an error: `a frame offset must not read the row`. The default of `LAG` and `LEAD` is read for each row, so a subquery there may read the row. A `SELECT` item holding a subquery is named after the item as it is written, as for a grouped statement.

### Sets Read by an Open Result

Outside a transaction and at `READ COMMITTED`, the result of a prepared `SELECT` reads the uncorrelated `IN`, `ANY` and `ALL` sets of its `WHERE` itself, except one a column is tested against in a top-level `AND`, which is read before the scan. The call that runs the statement reads no row. Each other set is read when a row the caller asks for first needs it, and a caller that stops reading has paid for the rows it took:

```sql
-- The first row passes by the first test, so taking it alone never reads refunds
SELECT id FROM orders WHERE id = 1 OR id IN (SELECT order_id FROM refunds);
```

This holds for a statement that:

- reads one table or table function; the rows of a view, a derived table or a CTE are read in the call
- asks no other subquery in its `WHERE`: no scalar one, no `EXISTS`, no correlated one, none compared with a row of values, and none that has a `WITH` of its own
- selects columns or `*`, with or without `DISTINCT`
- has no `ORDER BY`, `LIMIT`, `OFFSET`, `DISTINCT ON`, `GROUP BY`, set operation or `AS OF`
- is no part of another statement

Every other statement reads its sets in the call, as described [above](#prepared-subqueries).

A set the result reads is the one the statement's own moment gives: rows committed since the call are not in it. The statement's deadline holds for that read too. Until it has read its sets, an open result depends on the tables of those sets, so the row that first needs one ends the result with an error when, since the call:

| What happened | Error |
|---------------|-------|
| `close()` | `EngineNotOpen` |
| a `TRUNCATE` or `DROP TABLE` of any table | `ViewOvertaken` |
| a column added, dropped, renamed or modified in a table of the set, such a table renamed, a view of the set dropped or replaced, or a restore | `SchemaChanged` |

`ViewOvertaken` and `SchemaChanged` are retryable: the statement run again reads the set anew. The rows before that one are given as they were, and a result no row of which needs the set gives all its rows.

Such a result also counts as a handle on its database until it has read its sets, ends or is dropped. When it is the last handle, the engine closes then, its closing checkpoint included.

## Examples

### Example 1: Delete Orders from High-Value Customers

```sql
-- Create sample data
CREATE TABLE customers (
    id INTEGER PRIMARY KEY,
    name TEXT,
    total_spent FLOAT
);

CREATE TABLE orders (
    id INTEGER PRIMARY KEY,
    customer_id INTEGER,
    amount FLOAT
);

-- Insert sample data
INSERT INTO customers VALUES 
    (1, 'Alice', 1000.0),
    (2, 'Bob', 500.0),
    (3, 'Charlie', 2000.0);

INSERT INTO orders VALUES 
    (1, 1, 200.0),
    (2, 2, 100.0),
    (3, 3, 500.0);

-- Delete orders for customers who have spent more than 1000
DELETE FROM orders 
WHERE customer_id IN (
    SELECT id FROM customers WHERE total_spent > 1000
);
-- This will delete order #3 (Charlie's order)
```

### Example 2: Update Products in Premium Categories

```sql
-- Create sample data
CREATE TABLE categories (
    id INTEGER PRIMARY KEY,
    name TEXT,
    is_premium BOOLEAN
);

CREATE TABLE products (
    id INTEGER PRIMARY KEY,
    name TEXT,
    category TEXT,
    price FLOAT,
    discount FLOAT
);

-- Insert sample data
INSERT INTO categories VALUES 
    (1, 'Electronics', true),
    (2, 'Books', false),
    (3, 'Clothing', true);

INSERT INTO products VALUES 
    (1, 'Laptop', 'Electronics', 1000.0, 0.0),
    (2, 'Novel', 'Books', 20.0, 0.0),
    (3, 'Shirt', 'Clothing', 50.0, 0.0);

-- Apply discount to products in premium categories
UPDATE products 
SET discount = 0.15 
WHERE category IN (
    SELECT name FROM categories WHERE is_premium = true
);
-- This will update Laptop and Shirt with 15% discount
```

### Example 3: Scalar Subquery Examples

```sql
-- Find products priced above average
SELECT name, price FROM products 
WHERE price > (SELECT AVG(price) FROM products);

-- Delete orders below average for completed orders
DELETE FROM orders 
WHERE amount < (
    SELECT AVG(amount) FROM orders WHERE status = 'completed'
) AND status = 'pending';

-- Update salaries below company average
UPDATE employees 
SET salary = salary * 1.1 
WHERE salary < (
    SELECT AVG(salary) FROM employees
);
```

### Example 4: EXISTS/NOT EXISTS Examples

```sql
-- Check if any premium products exist
SELECT 'Premium products available' as message
WHERE EXISTS (
    SELECT 1 FROM products WHERE price > 1000
);

-- List all customers when no active orders exist
SELECT * FROM customers
WHERE NOT EXISTS (
    SELECT 1 FROM orders WHERE status = 'active'
);

-- Delete old logs when archive is complete
DELETE FROM logs
WHERE NOT EXISTS (
    SELECT 1 FROM archive_status WHERE status = 'in_progress'
);

-- Update all customers when recent orders exist
UPDATE customers
SET status = 'active'
WHERE EXISTS (
    SELECT 1 FROM orders 
    WHERE order_date > DATE_SUB(NOW(), 30, 'day')
);
```

### Example 5: Find Orphaned Records

```sql
-- Find products that reference non-existent categories
SELECT * FROM products 
WHERE category_id NOT IN (
    SELECT id FROM categories
);

-- Find orders without valid customers
SELECT * FROM orders 
WHERE customer_id NOT IN (
    SELECT id FROM customers
);
```

## Performance Considerations

1. **Subquery Size**: IN subqueries that return very large result sets may consume significant memory. Consider using JOINs for better performance in such cases.

2. **Indexing**: Ensure that columns used in subquery WHERE clauses are properly indexed for optimal performance.

3. **Execution Order**: Non-correlated subqueries are executed once per statement. Correlated subqueries are executed once per outer row.

4. **Correlated Subquery Performance**: Correlated subqueries execute the inner query for each outer row, which can be slow for large tables. Consider rewriting as JOINs when performance is critical.

## Limitations

Currently, Stoolap supports the following subquery features:

**Supported:**
- EXISTS and NOT EXISTS operators (both correlated and non-correlated)
- IN and NOT IN subqueries in WHERE clauses
- Scalar subqueries in WHERE clauses with comparison operators (=, !=, <>, >, <, >=, <=)
- Scalar subqueries in SELECT expressions
- Correlated subqueries (subqueries that reference columns from the outer query)
- Derived tables (subqueries in FROM clause)
- Subqueries in DELETE WHERE clauses
- Subqueries in UPDATE WHERE clauses
- Subqueries in UPDATE SET clauses
- Subqueries in INSERT VALUES
- Subqueries in ON CONFLICT DO UPDATE SET and WHERE, and in ON DUPLICATE KEY UPDATE
- Subqueries in RETURNING
- Subqueries in LIMIT and OFFSET
- Proper NULL handling for subqueries returning no rows
- Error detection for scalar subqueries returning multiple rows
- Optimization for EXISTS (stops on first row found)
- ANY/SOME and ALL operators for subquery comparisons

**Not Yet Supported:**

A subquery that no [prepared](#prepared-subqueries) plan runs is refused with an error rather than answered, in any statement and at any depth; `EXPLAIN` shows the statement as `Prepared: no (reason)`. Among the positions refused:

- A subquery in `RETURNING` outside the [prepared](#prepared-subqueries) shape
- An `UPDATE` that sets one column from a correlated subquery and another from an uncorrelated one, when one of its subqueries is outside the [prepared](#prepared-subqueries) shape
- `DISTINCT ON` expressions in a query that neither groups nor has window functions, and a `GROUP BY` expression outside the [prepared](#prepared-subqueries) shape
- `HAVING` in a query that also has window functions, outside the [prepared](#prepared-subqueries) shape
- A grouped `SELECT` list that holds both a correlated and an uncorrelated subquery
- A subquery inside a row of a `VALUES` list, and one in the `WHERE`, the `SELECT` list or the `ORDER BY` of a query over a view, a derived table or a `VALUES` list outside the [prepared](#prepared-subqueries) shape
- A subquery in the `ON` or the `WHERE` of a join that is not [prepared](#prepared-subqueries)
- The argument of `NTILE`, the offset of `LAG` and `LEAD`, or the position of `NTH_VALUE`, when the subquery reads the current row: the argument is one value per partition

The error reads, for example:

```
Compile error: Unsupported expression: scalar subquery outside a prepared plan
```

with `EXISTS`, `IN (subquery)` or `ANY or ALL` in place of `scalar subquery` for those forms.

A column `DEFAULT` and a `CHECK` constraint never hold a subquery: `CREATE TABLE` and `ALTER TABLE ... ADD COLUMN` refuse one when the constraint is declared.

### Nesting limits

A statement may nest at most 32 `SELECT`s inside one another, the outermost counted: subqueries, derived tables, and CTE bodies, which sit inside the statement that carries them. Its expressions may nest at most 64 deep, counted across those `SELECT`s: parentheses, function calls, `CASE`, unary operators such as `NOT`, and the subqueries themselves. A debug build of Stoolap, whose unoptimized code takes more stack for each level, allows 16 `SELECT`s and 32 expressions; `stoolap::parser::MAX_STATEMENT_DEPTH` and `MAX_EXPRESSION_DEPTH` hold the values of the build. The branches of a set operation sit side by side, so a long `UNION` nests nothing. A statement past either limit fails where it is parsed, before it runs:

```
statement nested too deeply: more than 32 SELECTs inside one another
statement nested too deeply: more than 64 expressions inside one another
```

A chain of one of `AND`, `OR` and `||`, such as `a = 1 OR a = 2 OR ...`, is read as a balanced tree, so it nests only the base-2 logarithm of its length: a chain of 20,000 terms nests 15 levels. Such a chain is one expression however it is parenthesized, so `SELECT a || (b || c), COUNT(*) FROM t GROUP BY (a || b) || c` groups by its select item. A chain of any other operator, such as `1 + 2 + 3`, nests one level per operator, its first operand deepest, and counts toward the expression limit: at the top of a select list it may hold one operator fewer than the limit, 63 in a release build. An operand nests under the operators above it only, so in `1 + 1 + 1 * 1 * 1` the product sits one level below the last `+`. The text Stoolap stores for a view, a column `DEFAULT` or a `CHECK` writes each operator and each operand of `NOT` in parentheses, and it reads back whatever its depth.

## Best Practices

1. **Use Subqueries for Dynamic Filtering**: Subqueries are ideal when you need to filter based on conditions that require querying other tables.

2. **Consider JOINs for Large Result Sets**: If a subquery returns many rows, a JOIN might be more efficient.

3. **Index Subquery Columns**: Ensure columns used in subquery WHERE clauses are indexed.

4. **Test with Representative Data**: Always test subqueries with realistic data volumes to ensure acceptable performance.

## Error Handling

Common errors when using subqueries:

```sql
-- Error: Subquery returns multiple columns (only first column is used)
DELETE FROM orders WHERE customer_id IN (
    SELECT id, name FROM customers  -- Only 'id' will be used
);

-- Error: Scalar subquery returns more than one row
UPDATE products SET discount = 0.1
WHERE price > (
    SELECT price FROM products WHERE category = 'Electronics'  
    -- Error if multiple products in Electronics category
);

-- Correct: Use aggregate function
UPDATE products SET discount = 0.1
WHERE price > (
    SELECT MAX(price) FROM products WHERE category = 'Electronics'
);
```

## Future Enhancements

Stoolap's subquery support is comprehensive. Planned enhancements include:

- Performance optimizations for correlated subqueries (caching, decorrelation)
- Lateral subqueries (LATERAL JOIN)

For the latest updates on subquery support, check the [Stoolap GitHub repository](https://github.com/stoolap/stoolap).
