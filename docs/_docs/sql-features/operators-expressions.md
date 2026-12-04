---
layout: doc
title: Operators and Expressions
category: SQL Features
order: 6
---

# Operators and Expressions

Stoolap supports a comprehensive set of SQL operators for building expressions in SELECT, WHERE, HAVING, and other clauses.

## Comparison Operators

| Operator | Description | Example |
|----------|-------------|---------|
| `=` | Equal | `WHERE id = 5` |
| `<>` or `!=` | Not equal | `WHERE status <> 'deleted'` |
| `<` | Less than | `WHERE price < 100` |
| `<=` | Less than or equal | `WHERE age <= 65` |
| `>` | Greater than | `WHERE score > 90` |
| `>=` | Greater than or equal | `WHERE date >= '2024-01-01'` |

### Row Comparisons

Two rows of the same number of values compare value by value, each pair as two values compare. `=` is false when a pair is unequal, else NULL when a pair holds a NULL, else true; `<>` is its negation. `<`, `<=`, `>` and `>=` are decided by the first pair that is not equal, and are NULL when that pair holds a NULL. `IS DISTINCT FROM` is true when any pair is distinct, and `IS NOT DISTINCT FROM` is its negation.

```sql
SELECT (1, 2) = (1, 2);          -- true
SELECT (1, NULL) = (2, 3);       -- false: the first pair decides
SELECT (1, NULL) = (1, 3);       -- NULL
SELECT (1, 2) < (1, 3);          -- true
SELECT (1, 2) < (2, NULL);       -- true: the first pair decides
SELECT (1, NULL) < (1, 3);       -- NULL
SELECT (1, NULL) IS NOT DISTINCT FROM (1, NULL);  -- true
```

A row `IN` a list of rows is true when a row of the list equals it, else NULL when the equality with one is NULL, else false; `NOT IN` is its negation. The rows of the list may hold any expression, such as `(a, b) IN ((1, 2), (b, a))`.

A row tested against a subquery that selects as many values, `(a, b) IN (SELECT x, y FROM u)` or `(a, b) < ANY (SELECT x, y FROM u)`, compares the row with each row the subquery gives by the same rule. `IN` and `op ANY` are true when one comparison is true, else NULL when one is NULL, else false; `op ALL` is false when one comparison is false, else NULL when one is NULL, else true. Over no rows `IN` and `ANY` are false and `ALL` is true.

A row compared with a subquery that selects as many values, `(a, b) = (SELECT x, y FROM u WHERE u.id = t.id)`, either way round, compares it with the one row the subquery gives, by the same rule. A subquery that gives no row gives a row of NULLs, and one that gives more than one row is an error.

A row is compared only with a row of as many values: `(1, 2) = (1, 2, 3)` and `(1, 2) = 1` are errors, and so is a row anywhere a single value is read, such as `SELECT (1, 2)` or `(1, 2) IS NULL`.

## Logical Operators

| Operator | Description | Example |
|----------|-------------|---------|
| `AND` | Both conditions true | `WHERE a > 1 AND b < 10` |
| `OR` | Either condition true | `WHERE status = 'active' OR status = 'pending'` |
| `XOR` | Exactly one condition true | `WHERE a XOR b` |
| `NOT` | Negates a condition | `WHERE NOT deleted` |

### Conditions

A value read as a condition is `TRUE`, `FALSE`, `NULL` or an INTEGER, which is true when it is not zero. The rule is the same wherever a condition stands: a `WHERE`, `HAVING` or `ON`, an operand of `AND`, `OR`, `XOR` or `NOT`, a `CASE WHEN`, a `CHECK`, the `FILTER` of an aggregate or a window function, and the first argument of `IIF`. A value of any other type is an error, `a condition must be BOOLEAN or INTEGER, got FLOAT`; write the comparison you mean, such as `WHERE f <> 0` or `WHERE s <> ''`, or `CAST(x AS BOOLEAN)`, which turns a value into a condition by the rules given in [CAST Operations]({% link _docs/sql-features/cast-operations.md %}).

The error comes as early as the type is known:

- a literal or a `CAST` whose type the statement writes, as in `WHERE 0.5`, `CASE WHEN 'yes' THEN ...` or `WHERE CAST(a AS FLOAT)`, fails the statement when it is parsed, before it reads a row;
- a `CHECK` on a column whose declared type is not a condition's, such as `CHECK (name)` on a TEXT column, fails the `CREATE TABLE` or `ALTER TABLE` that declares it;
- any other value, such as a column in a `WHERE`, a parameter or a computed value, fails the statement on the first row that reads it, so a statement that reads no row fails nothing.

An error a condition raises on a row, such as an `Integer overflow` from `ABS`, fails the statement, for `SELECT`, `UPDATE` and `DELETE`, on recent and on checkpointed rows alike. `AND` and `OR` evaluate their operands left to right and stop at the first one that decides the result, so `WHERE id = 1 OR ABS(x) >= 0` raises nothing for the row with `id = 1`, while `WHERE ABS(x) >= 0 OR id = 1` fails on it. An INTEGER operand decides as a condition does: `0 AND ABS(x) >= 0` is false and `1 OR ABS(x) >= 0` is true, and neither reads `x`. `NOT` passes an error on. A row an index or a `LIMIT` leaves unread is never asked, so it raises nothing.

That order holds for the operands asked of one row. The conjuncts of a `WHERE`, the parts its `AND`s join, may be asked in the order the plan chooses: a conjunct the table scan applies, such as `n = 1`, runs before one kept in memory; among those the scan applies, one that can raise an error, such as `ABS(x) >= 0`, runs after those that cannot; and the semantic cache can answer from the rows a cached conjunct already selected. A row such a conjunct excludes is never asked the others, so `WHERE 'x' REGEXP p AND n = 1` raises nothing for a row with `n = 0` whose `p` is not a valid pattern, where `SELECT 'x' REGEXP p AND n = 1` fails on it. Whether such an error is raised can therefore depend on the plan and on what the cache holds; the rows a statement returns do not.

A function of your own that writes to its transaction from inside a WHERE is not covered yet; see [Known Limitations]({{ '/docs/development/known-limitations/' | relative_url }}).

`XOR` returns true when exactly one operand is true:

```sql
SELECT true XOR false;   -- true
SELECT true XOR true;    -- false
SELECT false XOR false;  -- false
```

## Arithmetic Operators

| Operator | Description | Example |
|----------|-------------|---------|
| `+` | Addition | `SELECT price + tax` |
| `-` | Subtraction | `SELECT total - discount` |
| `*` | Multiplication | `SELECT quantity * price` |
| `/` | Division | `SELECT total / count` |
| `%` | Modulo (remainder) | `SELECT id % 10` |

INTEGER arithmetic is exact. A result outside the INTEGER range is an `Integer overflow` error, for every operator and for `ABS`: `9223372036854775807 + 1`, `-(-9223372036854775807 - 1)`, `(-9223372036854775807 - 1) / -1` and `ABS(-9223372036854775807 - 1)` are errors. Division truncates toward zero (`7 / 2` is 3, `-7 / 2` is -3), and the remainder takes the sign of the dividend (`-7 % 2` is -1). Dividing by zero, with `/`, `%` or `MOD`, returns NULL.

An operation with a FLOAT operand is FLOAT arithmetic. When both operands are finite and the result of `+`, `-`, `*` or `/` is not, the statement fails with `Float overflow in arithmetic operation: 1e308 and 10`, wherever the expression stands: the SELECT list, WHERE, HAVING, ORDER BY, an aggregate's or a window's argument, an UPDATE or an INSERT. An operand that is already infinite, read from a stored value or written as `CAST('inf' AS FLOAT)`, gives an infinite result as before. Dividing by zero returns NULL.

The operands of `+`, `-`, `*`, `/`, `%` and unary `-` are INTEGER, FLOAT or NULL; a NULL operand gives NULL. Any other operand is an error naming its type, wherever the expression stands: `'42' + 1`, `s * 2` over a TEXT column and `TRUE + 1` fail with `arithmetic needs INTEGER or FLOAT, got TEXT` (or `BOOLEAN`). A text holding a number is not converted; write `CAST(s AS INTEGER)`. A timestamp is the exception: it adds or subtracts an INTEGER number of days, an INTERVAL or text that reads as one, and subtracting two timestamps gives their difference, as [Date and Time]({% link _docs/data-types/date-and-time.md %}) describes. An operand from a column is checked on the rows the expression is computed for, so a table with no rows raises nothing.

## Bitwise Operators

| Operator | Description | Example |
|----------|-------------|---------|
| `&` | Bitwise AND | `SELECT flags & 15` |
| `\|` | Bitwise OR | `SELECT flags \| 16` |
| `^` | Bitwise XOR | `SELECT a ^ b` |
| `~` | Bitwise NOT | `SELECT ~flags` |
| `<<` | Left shift | `SELECT 1 << 4` (returns 16) |
| `>>` | Right shift | `SELECT 16 >> 2` (returns 4) |

A shift moves the bits of the 64-bit INTEGER by 0 to 63 places: `1 << 63` is the smallest INTEGER, and `>>` keeps the sign (`-8 >> 1` is -4). A negative shift amount, or one of 64 or more, is an error.

## String Operators

### Concatenation

```sql
-- Using || operator
SELECT first_name || ' ' || last_name AS full_name FROM users;

-- Using CONCAT function
SELECT CONCAT(first_name, ' ', last_name) AS full_name FROM users;
```

### Pattern Matching

LIKE, ILIKE, GLOB and REGEXP read both the value and the pattern as text, as `CAST(... AS TEXT)` gives it, whatever their type. So `15 LIKE '1%'` is true, a TIMESTAMP is matched against its text `'2024-01-01T12:00:00+00:00'`, and `DATE '2024-01-01'` as a pattern is the text `'2024-01-01T00:00:00+00:00'`. A NULL on either side gives NULL, so `NOT (x LIKE p)` keeps no row where `x` is NULL. ILIKE folds case for any character, not only ASCII ones: `'Émile' ILIKE 'é%'` is true.

#### LIKE (Case-Sensitive)

```sql
-- % matches any sequence of characters
SELECT * FROM products WHERE name LIKE 'Apple%';      -- Starts with 'Apple'
SELECT * FROM products WHERE name LIKE '%Phone';      -- Ends with 'Phone'
SELECT * FROM products WHERE name LIKE '%Pro%';       -- Contains 'Pro'

-- _ matches any single character
SELECT * FROM products WHERE code LIKE 'A_C';         -- Matches 'ABC', 'A1C', etc.

-- NOT LIKE
SELECT * FROM products WHERE name NOT LIKE '%test%';
```

#### ILIKE (Case-Insensitive)

```sql
-- Same as LIKE but ignores case
SELECT * FROM products WHERE name ILIKE 'apple%';     -- Matches 'Apple', 'APPLE', 'apple'
SELECT * FROM users WHERE email ILIKE '%@gmail.com';

-- NOT ILIKE
SELECT * FROM users WHERE name NOT ILIKE 'admin%';
```

#### LIKE with ESCAPE

Use the ESCAPE clause when your pattern needs to match literal `%` or `_` characters:

```sql
-- Match values containing a literal '%' character
SELECT * FROM metrics WHERE label LIKE '%!%%' ESCAPE '!';

-- Match values containing a literal '_' character
SELECT * FROM codes WHERE code LIKE 'A!_B' ESCAPE '!';
```

The escape character can be any single character. The character immediately after the escape stands for itself instead of a wildcard, whatever it is: `'a!b'` matches `ab`, and `'a!!b'` matches `a!b`. An escape at the end of the pattern stands for itself. The same holds for a pattern from a parameter, a column or an expression.

#### GLOB (Shell-Style Patterns)

```sql
-- * matches any sequence of characters (like % in LIKE)
SELECT * FROM files WHERE name GLOB '*.txt';

-- ? matches any single character (like _ in LIKE)
SELECT * FROM files WHERE name GLOB 'file?.dat';

-- [...] matches any character in the set
SELECT * FROM files WHERE name GLOB '[abc]*';

-- NOT GLOB
SELECT * FROM files WHERE name NOT GLOB '*.tmp';
```

#### REGEXP (Regular Expressions)

```sql
-- Full regex pattern matching (Rust regex syntax)
SELECT * FROM logs WHERE message REGEXP 'error|warning';
SELECT * FROM users WHERE email REGEXP '^[a-z]+@[a-z]+\.[a-z]+$';
SELECT * FROM data WHERE value REGEXP '[0-9]{3}-[0-9]{4}';

-- NOT REGEXP
SELECT * FROM logs WHERE message NOT REGEXP 'debug|trace';
```

Invalid regex patterns return an error instead of silently matching nothing. A pattern written as a literal, or as an expression of literals such as `'[' || ''`, is checked before the statement reads a row, so it fails even over a table without rows; one read from a column is checked for each row that reaches it.

#### Parameterized Patterns

All pattern matching operators support parameterized patterns. The pattern is compiled once and reused for every row:

```sql
-- LIKE with parameter
SELECT * FROM products WHERE name LIKE $1;

-- REGEXP with parameter
SELECT * FROM logs WHERE message REGEXP $1;

-- GLOB with parameter
SELECT * FROM files WHERE name GLOB $1;
```

## Range Operators

### BETWEEN

```sql
-- Inclusive range check
SELECT * FROM products WHERE price BETWEEN 10 AND 100;

-- Equivalent to:
SELECT * FROM products WHERE price >= 10 AND price <= 100;

-- Works with dates
SELECT * FROM orders WHERE order_date BETWEEN '2024-01-01' AND '2024-12-31';

-- NOT BETWEEN
SELECT * FROM products WHERE price NOT BETWEEN 10 AND 100;
```

### IN

```sql
-- Check if value is in a list
SELECT * FROM products WHERE category IN ('Electronics', 'Computers', 'Phones');

-- With numbers
SELECT * FROM orders WHERE status_id IN (1, 2, 3);

-- NOT IN
SELECT * FROM products WHERE category NOT IN ('Discontinued', 'Archived');

-- With subquery
SELECT * FROM customers WHERE id IN (SELECT customer_id FROM orders WHERE total > 1000);
```

## JSON Operators

| Operator | Description | Example |
|----------|-------------|---------|
| `->` | JSON access (returns JSON) | `data -> 'key'` |
| `->>` | JSON access (returns TEXT) | `data ->> 'key'` |

```sql
-- Extract as JSON (preserves JSON type)
SELECT data -> 'address' FROM users;

-- Extract as text (always returns a string)
SELECT data ->> 'name' FROM users;

-- Nested access
SELECT data -> 'address' ->> 'city' FROM users;

-- In WHERE clause
SELECT * FROM products WHERE attributes ->> 'color' = 'red';
```

These are shorthand for `JSON_EXTRACT`. See [JSON Support]({% link _docs/data-types/json-support.md %}) for more JSON functions.

## NULL Operators

```sql
-- Check for NULL
SELECT * FROM users WHERE deleted_at IS NULL;

-- Check for NOT NULL
SELECT * FROM users WHERE email IS NOT NULL;

-- Note: = and <> don't work with NULL
SELECT * FROM users WHERE value = NULL;    -- Always returns no rows!
SELECT * FROM users WHERE value IS NULL;   -- Correct way
```

### IS DISTINCT FROM / IS NOT DISTINCT FROM

NULL-safe comparison operators that treat NULL as a comparable value:

```sql
-- IS DISTINCT FROM: returns true when values differ (treats NULLs as equal)
SELECT * FROM t WHERE a IS DISTINCT FROM b;

-- NULL IS DISTINCT FROM NULL → false (they are "the same")
-- NULL IS DISTINCT FROM 1   → true  (they differ)
-- 1 IS DISTINCT FROM 1      → false (they are equal)
-- 1 IS DISTINCT FROM 2      → true  (they differ)

-- IS NOT DISTINCT FROM: NULL-safe equality
SELECT * FROM t WHERE a IS NOT DISTINCT FROM b;

-- NULL IS NOT DISTINCT FROM NULL → true
-- NULL IS NOT DISTINCT FROM 1   → false
-- 1 IS NOT DISTINCT FROM 1      → true
```

Unlike `=` and `<>`, these operators never return NULL. They always produce true or false.

## CASE Expression

```sql
-- Simple CASE
SELECT name,
    CASE status
        WHEN 'A' THEN 'Active'
        WHEN 'I' THEN 'Inactive'
        WHEN 'P' THEN 'Pending'
        ELSE 'Unknown'
    END AS status_name
FROM users;

-- Searched CASE
SELECT name, salary,
    CASE
        WHEN salary >= 100000 THEN 'Executive'
        WHEN salary >= 70000 THEN 'Senior'
        WHEN salary >= 40000 THEN 'Mid-level'
        ELSE 'Entry-level'
    END AS level
FROM employees;
```

Each `WHEN` of a searched CASE is a condition, read by the rule in [Conditions](#conditions); a simple CASE compares its value with each `WHEN` instead.

## Operator Precedence

From highest to lowest:

1. `()` - Parentheses
2. `~` - Bitwise NOT
3. `*`, `/`, `%` - Multiplication, division, modulo
4. `+`, `-` - Addition, subtraction
5. `<<`, `>>` - Bit shifts
6. `&` - Bitwise AND
7. `^` - Bitwise XOR
8. `|` - Bitwise OR
9. `=`, `<>`, `<`, `<=`, `>`, `>=` - Comparisons
10. `NOT` - Logical NOT
11. `AND` - Logical AND
12. `OR` - Logical OR

Use parentheses to control evaluation order:

```sql
-- Without parentheses: AND has higher precedence than OR
SELECT * FROM products WHERE category = 'A' OR category = 'B' AND price > 100;
-- Equivalent to: category = 'A' OR (category = 'B' AND price > 100)

-- With parentheses: explicit grouping
SELECT * FROM products WHERE (category = 'A' OR category = 'B') AND price > 100;
```

## Examples

### Complex WHERE Clauses

```sql
SELECT * FROM orders
WHERE status IN ('pending', 'processing')
  AND total BETWEEN 100 AND 1000
  AND customer_name ILIKE '%smith%'
  AND created_at >= DATE_SUB(NOW(), 30, 'day');
```

### Computed Columns

```sql
SELECT
    product_name,
    quantity,
    unit_price,
    quantity * unit_price AS line_total,
    CASE WHEN quantity >= 10 THEN 0.1 ELSE 0 END AS discount_rate,
    quantity * unit_price * (1 - CASE WHEN quantity >= 10 THEN 0.1 ELSE 0 END) AS final_price
FROM order_items;
```

### Bitwise Flags

```sql
-- Check if specific bit is set
SELECT * FROM permissions WHERE (flags & 4) = 4;  -- Check bit 2

-- Set a bit
UPDATE permissions SET flags = flags | 4 WHERE user_id = 1;

-- Clear a bit
UPDATE permissions SET flags = flags & ~4 WHERE user_id = 1;
```
