---
layout: doc
title: JOIN Operations
category: SQL Features
order: 2
---

# JOIN Operations

Stoolap supports SQL JOIN operations to combine data from multiple tables based on related columns.

## Overview

Stoolap supports SQL JOIN operations to combine data from multiple tables based on related columns. These operations are fundamental for relational data operations and complex queries.

When a join's `WHERE` contains no subqueries and the whole predicate or a top-level `AND` term is a statement constant that evaluates to `FALSE` or `NULL`, column names are still checked. Table functions on either side, including in nested joins, do not evaluate arguments or produce rows. Nested joins skip row evaluation just as a two-source join does; sources that are read to obtain their columns, such as derived tables or `VALUES`, can still report errors.

In a join with `LIMIT 0`, table functions can validate and evaluate their arguments without producing rows, including with `ORDER BY`. Column names are still checked. This shortcut does not apply to grouped, aggregate, window, or `DISTINCT` queries, or when a `WHERE` term must be evaluated on the joined row. A term on both sides of a join, or on the side an outer join pads with `NULL`, can require that evaluation.

## Supported JOIN Types

Stoolap supports the following JOIN types:

### INNER JOIN

An INNER JOIN returns rows when there is a match in both tables.

```sql
SELECT a.id, a.name, b.category
FROM table_a AS a
INNER JOIN table_b AS b ON a.id = b.a_id;
```

### LEFT JOIN (or LEFT OUTER JOIN)

A LEFT JOIN returns all rows from the left table, and the matched rows from the right table. When no match is found, NULL values are returned for columns from the right table.

```sql
SELECT c.id, c.name, o.order_date
FROM customers AS c
LEFT JOIN orders AS o ON c.id = o.customer_id;
```

### RIGHT JOIN (or RIGHT OUTER JOIN)

A RIGHT JOIN returns all rows from the right table, and the matched rows from the left table. When no match is found, NULL values are returned for columns from the left table.

```sql
SELECT o.id, o.order_date, c.name
FROM orders AS o
RIGHT JOIN customers AS c ON o.customer_id = c.id;
```

### FULL OUTER JOIN

A FULL OUTER JOIN returns all rows when there is a match in either table. Non-matching rows from both tables are included with NULL values for the missing side.

```sql
SELECT c.id, c.name, o.order_date
FROM customers AS c
FULL OUTER JOIN orders AS o ON c.id = o.customer_id;
```

### CROSS JOIN

A CROSS JOIN returns the Cartesian product of both tables - every row from the first table combined with every row from the second table. No ON clause is used.

```sql
SELECT p.name AS product, c.name AS color
FROM products AS p
CROSS JOIN colors AS c;
```

A join with no condition (a `CROSS JOIN`, `FROM a, b`, or a `JOIN` without `ON`) under a `LIMIT` of at most 100, with no `ORDER BY`, grouping, aggregate, window function or `DISTINCT`, pairs the first rows of one side with the rows of the other as they come, and stops once it has its rows. It takes no more than `LIMIT` plus `OFFSET` rows of the side it pairs. When that side computes its rows as they are read, as a table, a derived table or a view does, a row past those is never computed, and a value that would fail in that row raises no error. A side that computes all of its rows before the join reads one, as a `VALUES` list does, raises an error in any of them. Without an `ORDER BY`, which pairs it answers is unspecified.

### NATURAL JOIN

A NATURAL JOIN automatically matches on all columns with the same name in both tables. Common columns appear once in the result (not duplicated).

```sql
-- Automatically joins on all columns shared between t1 and t2
SELECT * FROM employees NATURAL JOIN departments;
```

Variants:

```sql
-- NATURAL LEFT JOIN (preserves all rows from left table)
SELECT * FROM employees NATURAL LEFT JOIN departments;

-- NATURAL RIGHT JOIN (preserves all rows from right table)
SELECT * FROM employees NATURAL RIGHT JOIN departments;

-- NATURAL FULL JOIN (preserves all rows from both tables)
SELECT * FROM employees NATURAL FULL JOIN departments;

-- NATURAL INNER JOIN, the same as NATURAL JOIN
SELECT * FROM employees NATURAL INNER JOIN departments;
```

`OUTER` may follow `LEFT`, `RIGHT` and `FULL`, as in `NATURAL FULL OUTER JOIN`.

No `ON` or `USING` clause is needed. If both tables have columns `id` and `dept_id`, the join matches on both.

## JOIN Syntax

The basic syntax for JOIN operations in Stoolap is:

```sql
SELECT column1, column2, ...
FROM table1
[JOIN_TYPE] JOIN table2
ON table1.column_name = table2.column_name;
```

Where:
- `JOIN_TYPE` is the type of join (INNER, LEFT, RIGHT, FULL OUTER, CROSS)
- The `ON` clause specifies the join condition (not used for CROSS JOIN)

### USING Clause

The `USING` clause is shorthand for joining on columns with the same name. The joined column appears once in the result.

```sql
-- Instead of: ON t1.dept_id = t2.dept_id
SELECT emp_name, dept_name
FROM employees
JOIN departments USING (dept_id);

-- Works with LEFT and RIGHT joins
SELECT emp_name, dept_name
FROM employees
LEFT JOIN departments USING (dept_id);

-- Multiple columns
SELECT *
FROM orders
JOIN returns USING (order_id, product_id);
```

The merged column of an inner or left join reads the left table's column, that of a right join the right table's, and that of a full join the first of the two that is not NULL, `COALESCE(t.id, u.id)`: in `t RIGHT JOIN u USING (id)` or `t FULL JOIN u USING (id)`, a row only `u` has shows `u.id` as its `id`, in `*`, the `SELECT` list, `WHERE`, `GROUP BY` and every other clause. `t.id` and `u.id` keep reading their own table.

To a `GROUP BY` the merged column and the table's column it reads are two columns: when a query groups by one of them, naming the other in the `SELECT` list, `HAVING` or `ORDER BY` outside an aggregate or a window function is an error, whatever the join type and whether or not the query holds a subquery. List both to read both. The `WHERE` reads rows, not groups, so either name works there:

```sql
SELECT t.id, COUNT(*) FROM t JOIN u USING (id) GROUP BY t.id ORDER BY t.id;
SELECT id, COUNT(*), (SELECT MAX(a) FROM s) FROM t JOIN u USING (id) GROUP BY t.id;
-- error: Column 'id' not found
SELECT id, t.id, COUNT(*) FROM t JOIN u USING (id) GROUP BY id, t.id;
```

When a side is itself a join holding two columns of the name, a `USING` or `NATURAL` join merges the first of them, the one its bare name reads: in `t LEFT JOIN u ON u.id = t.id JOIN s USING (id)` the condition is `s.id = t.id`, so a `t` row without a `u` row still joins. When the side is a `USING` or `NATURAL` join itself, the merge reads its merged column: in `t RIGHT JOIN u USING (id) JOIN s USING (id)` the condition is `s.id = u.id`, and in `t FULL JOIN u USING (id) FULL JOIN s USING (id)` it is `s.id = COALESCE(t.id, u.id)`.

A `USING` or `NATURAL` join that is a side of another join keeps its tables' columns their own. In `t LEFT JOIN u USING (id) JOIN s ON s.id = t.id`, `t.id` and `u.id` are each their table's column, `u.id` is NULL where `u` has no row, `u.*` and `t.*` each hold their table's `id`, and `*` shows the merged column once:

```sql
SELECT t.id, u.id FROM t LEFT JOIN u USING (id) JOIN s ON s.id = t.id;
-- a t row with no u row: t.id, u.id = NULL
```

### Column names

A bare column name in a join names one column. A name that two sources have, and that no `USING` or `NATURAL` join merges, is an error, `column reference 'id' is ambiguous`, in every clause: the `SELECT` list, `WHERE`, `ON`, `GROUP BY`, `HAVING`, `ORDER BY`, `DISTINCT ON`, a window and an aggregate's argument. Qualify it with its source. The bare name of a merged column reads the merged column, unless another source of the join also has a column of that name; then it is ambiguous as well. An `ORDER BY`, `DISTINCT ON` or `GROUP BY` key that is a bare `SELECT` alias reads the alias and is not ambiguous, and so does a name in `HAVING` that is the alias of an aggregate or of a `GROUP BY` item, outside an aggregate's argument. A name inside a key's expression, any other name in `HAVING` and a name in a window read the sources' columns.

```sql
SELECT id FROM t JOIN u ON u.id = t.a;                    -- error: ambiguous
SELECT t.id FROM t JOIN u ON u.id = t.a;                  -- t's id
SELECT id FROM t JOIN u USING (id);                       -- the merged id
SELECT id FROM t JOIN u USING (id) JOIN s ON s.id = t.id; -- error: s has an id too
```

## Examples

### Basic JOIN Example

```sql
-- Create test tables
CREATE TABLE categories (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL
);

CREATE TABLE products (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    category_id INTEGER,
    price FLOAT
);

-- Insert test data
INSERT INTO categories (id, name) VALUES 
(1, 'Electronics'),
(2, 'Clothing'),
(3, 'Food');

INSERT INTO products (id, name, category_id, price) VALUES 
(1, 'Smartphone', 1, 899.99),
(2, 'Laptop', 1, 1299.99),
(3, 'T-Shirt', 2, 24.99),
(4, 'Jeans', 2, 49.99),
(5, 'Bread', 3, 3.49);

-- Simple INNER JOIN
SELECT p.id, p.name, p.price, c.name AS category
FROM products p
INNER JOIN categories c ON p.category_id = c.id
ORDER BY p.id;
```

### Comprehensive JOIN Example

```sql
-- Create test tables
CREATE TABLE customers (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    email TEXT
);

CREATE TABLE orders (
    id INTEGER PRIMARY KEY,
    customer_id INTEGER,
    order_date TIMESTAMP,
    total FLOAT
);

CREATE TABLE order_items (
    id INTEGER PRIMARY KEY,
    order_id INTEGER,
    product_id INTEGER,
    quantity INTEGER,
    price FLOAT
);

-- Insert test data
INSERT INTO customers (id, name, email) VALUES 
(1, 'John Doe', 'john@example.com'),
(2, 'Jane Smith', 'jane@example.com'),
(3, 'Robert Johnson', 'robert@example.com');

INSERT INTO orders (id, customer_id, order_date, total) VALUES 
(101, 1, '2023-01-15', 126.49),
(102, 1, '2023-02-20', 89.99),
(103, 2, '2023-01-25', 54.98),
(104, 3, '2023-03-10', 199.99);

-- LEFT JOIN to include all customers
SELECT c.id, c.name, o.id AS order_id, o.order_date
FROM customers c
LEFT JOIN orders o ON c.id = o.customer_id
ORDER BY c.id, o.id;
```

### Multi-Table JOINs

```sql
-- Multi-table joins
SELECT c.name, o.id AS order_id, o.order_date, oi.product_id, oi.quantity, oi.price
FROM customers c
INNER JOIN orders o ON c.id = o.customer_id
INNER JOIN order_items oi ON o.id = oi.order_id
ORDER BY c.id, o.id, oi.id;
```

### Self JOIN Example

```sql
-- Create employees table with self-referencing manager_id
CREATE TABLE employees (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    title TEXT,
    manager_id INTEGER
);

-- Insert test data for hierarchy
INSERT INTO employees (id, name, title, manager_id) VALUES 
(1, 'John Smith', 'CEO', NULL),
(2, 'Jane Doe', 'CTO', 1),
(3, 'Robert Johnson', 'CFO', 1),
(4, 'Emily Brown', 'Engineering Manager', 2),
(5, 'Michael Wilson', 'Developer', 4);

-- Self JOIN to show employee-manager relationship
SELECT e.id, e.name, e.title, m.name AS manager_name, m.title AS manager_title
FROM employees e
LEFT JOIN employees m ON e.manager_id = m.id
ORDER BY e.id;
```

## JOIN Performance Considerations

Based on the implementation and test files:

- **Indexing Join Columns**: For optimal performance, create indexes on columns used in JOIN conditions
- **Parallel Processing**: Stoolap uses parallel execution for large joins
- **Join Order**: The order of joined tables can impact performance
- **Column Selection**: Only select columns you need to minimize data transfer
- **Filter Early**: Apply WHERE conditions before joins when possible to reduce the number of rows processed

## JOIN with NULL Values

- In INNER JOIN, rows with NULL values in the join columns do not match (NULL ≠ NULL)
- In LEFT JOIN, all rows from the left table are included, with NULLs for non-matching right table values
- In RIGHT JOIN, all rows from the right table are included, with NULLs for non-matching left table values
- In FULL OUTER JOIN, unmatched rows from both sides are included with NULL padding
- The IS NULL operator can be used in join conditions for special cases

## Errors in JOIN Conditions

An error a condition raises for a row the join returns, such as an integer overflow in the WHERE clause, is the statement's error on every join algorithm, as it is in a query on one table. A condition in the ON clause is asked only of the pairs the join keys form, so a row that forms no pair does not raise it. A WHERE condition on one table may be asked of that table's rows before they are joined, so a row that joins nothing can raise it too.

## Best Practices

1. **Use Table Aliases**: Improves readability, especially in complex queries
2. **Column Qualification**: Always qualify column names with table aliases in multi-table queries
3. **Join Conditions**: Use correct and meaningful join conditions
4. **Consider JOIN Type**: Choose the appropriate JOIN type for your query requirements
5. **Index Join Columns**: Ensure join columns are indexed for performance
6. **Test with Representative Data**: Validate join behavior with varied test data

## Limitations

- Large joins can be memory-intensive, especially without proper filtering
- Complex joins with many tables may require careful optimization
- Implicit CROSS JOIN (comma syntax: `FROM a, b`) is supported

## Join Algorithm Selection

Stoolap automatically selects the optimal join algorithm based on data characteristics:

| Algorithm | Used When | Complexity |
|-----------|-----------|------------|
| **Hash Join** | Equality conditions, larger tables | O(N+M) |
| **Index Nested Loop** | PK/index lookups, especially with LIMIT | O(N*log M) |
| **Nested Loop** | Non-equality conditions, CROSS JOIN, small tables | O(N*M) |

The query optimizer considers table sizes and available indexes when choosing algorithms. Index Nested Loop is preferred when one side can use an index lookup. Without a LIMIT, a primary key join fetches its matches in one batch, while a join on a secondary index looks each key up as it goes.

On a persistent database, a join with a LIMIT also probes the index of a persistent table: the hot index for rows not sealed yet, and each volume's side file for sealed rows, under the same decision the scan makes per volume. Each probe takes at most 1024 row ids for one key, and the table refuses a probe when a volume has no side file for the column, a key has more ids than that or too large a share of a volume, the index cache refuses the read, or a seal, commit or TRUNCATE lands across the probe. A refused probe sends the whole join to the hash path once, so the result is the same either way. `PRAGMA INDEX_READ_STATS` counts the probes and the rows the side files served.
