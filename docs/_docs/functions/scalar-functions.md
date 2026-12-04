---
layout: doc
title: Scalar Functions
category: Functions
order: 2
---

# Scalar Functions

Stoolap provides a comprehensive set of scalar functions that operate on individual values and return a single result. This document covers all available scalar functions organized by category.

## String Functions

### UPPER
Converts a string to uppercase.

```sql
SELECT UPPER('hello');                     -- Returns 'HELLO'
SELECT UPPER(name) FROM users;
```

### LOWER
Converts a string to lowercase.

```sql
SELECT LOWER('HELLO');                     -- Returns 'hello'
SELECT LOWER(email) FROM users;
```

### LENGTH / CHAR_LENGTH
Returns the number of characters in a string.

```sql
SELECT LENGTH('hello');                    -- Returns 5
SELECT CHAR_LENGTH('hello');               -- Same as LENGTH
```

### SUBSTRING / SUBSTR
Extracts a substring from a string.

```sql
-- SUBSTRING(string, start [, length])
SELECT SUBSTRING('hello world', 1, 5);     -- Returns 'hello'
SELECT SUBSTRING('hello world', 7);        -- Returns 'world'
SELECT SUBSTR('hello', 2, 3);              -- Returns 'ell'
```

Note: Position is 1-indexed (first character is at position 1).

### CONCAT
Concatenates two or more strings.

```sql
SELECT CONCAT('hello', ' ', 'world');      -- Returns 'hello world'
SELECT CONCAT(first_name, ' ', last_name) AS full_name FROM users;
```

### CONCAT_WS
Concatenates strings with a separator (Concatenate With Separator).

```sql
-- CONCAT_WS(separator, string1, string2, ...)
SELECT CONCAT_WS(', ', 'apple', 'banana', 'cherry');  -- Returns 'apple, banana, cherry'
SELECT CONCAT_WS('-', city, state, zip) AS address FROM customers;
```

Note: NULL values are skipped.

### TRIM / LTRIM / RTRIM
Removes whitespace, or the characters given as the optional second argument, from strings.

```sql
SELECT TRIM('  hello  ');                  -- Returns 'hello'
SELECT LTRIM('  hello');                   -- Returns 'hello'
SELECT RTRIM('hello  ');                   -- Returns 'hello'
SELECT TRIM('xxhelloxx', 'x');             -- Returns 'hello'
SELECT LTRIM('--hello', '-');              -- Returns 'hello'
SELECT RTRIM('hello!!', '!');              -- Returns 'hello'
```

The SQL-standard `TRIM(LEADING | TRAILING | BOTH chars FROM str)` form is not supported.

### LPAD / RPAD
Pads a string to a specified length.

```sql
-- LPAD(string, length [, pad_string])
SELECT LPAD('42', 5, '0');                 -- Returns '00042'
SELECT RPAD('hello', 10, '-');             -- Returns 'hello-----'
```

### LEFT / RIGHT
Returns characters from the left or right side of a string.

```sql
SELECT LEFT('hello world', 5);             -- Returns 'hello'
SELECT RIGHT('hello world', 5);            -- Returns 'world'
```

### REPLACE
Replaces occurrences of a substring.

```sql
SELECT REPLACE('hello world', 'world', 'there');  -- Returns 'hello there'
```

### REGEXP_REPLACE
Replaces the matches of a regular expression, written in the syntax the `REGEXP` operator takes. `$1` or `${name}` in the replacement inserts a capture group; `$$` is a literal `$`.

Without a fourth argument every match is replaced. A fourth argument holds flags: `g` replaces every match (without it only the first), `i` matches case-insensitively. Any other flag is an error.

```sql
SELECT REGEXP_REPLACE('a1b22c333', '[0-9]+', '#');          -- Returns 'a#b#c#'
SELECT REGEXP_REPLACE('a1b22c333', '[0-9]+', '#', '');      -- Returns 'a#b22c333'
SELECT REGEXP_REPLACE('Hello hello', 'hello', 'bye', 'gi'); -- Returns 'bye bye'
SELECT REGEXP_REPLACE('2024-03-15', '(\d+)-(\d+)-(\d+)', '${3}.${2}.$1'); -- Returns '15.03.2024'
```

A NULL in any argument gives NULL. A pattern that does not compile is an error naming it.

### REVERSE
Reverses a string.

```sql
SELECT REVERSE('hello');                   -- Returns 'olleh'
```

### REPEAT
Repeats a string a specified number of times.

```sql
SELECT REPEAT('ab', 3);                    -- Returns 'ababab'
```

REPEAT, LPAD, RPAD, REPLACE and REGEXP_REPLACE build a result of at most 10 MB (10,485,760 bytes). A call that would build more is an error, raised before the result is built: `LPAD('a', 20000000)` and `REPEAT('ab', 6000000)` are errors.

### LOCATE
Finds the position of a substring within a string.

```sql
-- LOCATE(substring, string [, start_position])
SELECT LOCATE('l', 'hello');               -- Returns 3 (1-based)
SELECT LOCATE('o', 'hello world', 6);      -- Returns 8 (second 'o', starting from position 6)
```

Returns 0 if not found.

### POSITION
SQL standard syntax for finding substring position.

```sql
SELECT POSITION('l' IN 'hello');           -- Returns 3
```

### STRPOS
PostgreSQL-style function for finding substring position.

```sql
-- STRPOS(string, substring)
SELECT STRPOS('hello', 'l');               -- Returns 3
```

### INSTR
Finds the position of a substring (string first, then substring).

```sql
-- INSTR(string, substring)
SELECT INSTR('hello', 'l');                -- Returns 3
```

### SPLIT_PART
Splits a string by a delimiter and returns a specific part.

```sql
-- SPLIT_PART(string, delimiter, part_number)
SELECT SPLIT_PART('a,b,c', ',', 2);        -- Returns 'b'
```

### CHAR
Returns the character for an ASCII/Unicode code point.

```sql
SELECT CHAR(65);                           -- Returns 'A'
SELECT CHAR(97);                           -- Returns 'a'
```

### STARTS_WITH
Returns true if a string starts with the specified prefix.

```sql
SELECT STARTS_WITH('Hello World', 'Hello');    -- Returns true
SELECT STARTS_WITH('Hello World', 'World');    -- Returns false
SELECT * FROM users WHERE STARTS_WITH(email, 'admin');
```

### ENDS_WITH
Returns true if a string ends with the specified suffix.

```sql
SELECT ENDS_WITH('Hello World', 'World');      -- Returns true
SELECT ENDS_WITH('Hello World', 'Hello');      -- Returns false
SELECT * FROM users WHERE ENDS_WITH(email, '.com');
```

### CONTAINS
Returns true if a string contains the specified substring.

```sql
SELECT CONTAINS('Hello World', 'lo Wo');       -- Returns true
SELECT CONTAINS('Hello World', 'xyz');          -- Returns false
SELECT * FROM products WHERE CONTAINS(name, 'organic');
```

### COLLATE
Applies a specific collation for sorting and comparison.

```sql
SELECT COLLATE('Hello', 'NOCASE');
SELECT * FROM users ORDER BY COLLATE(name, 'NOCASE');
```

Supported collations:
- `BINARY` - Case-sensitive, accent-sensitive
- `NOCASE`, `CASE_INSENSITIVE` - Case-insensitive
- `NOACCENT`, `ACCENT_INSENSITIVE` - Accent-insensitive
- `NUMERIC` - Compare strings as numbers

## Numeric Functions

### ABS
Returns the absolute value.

```sql
SELECT ABS(-10);                           -- Returns 10
SELECT ABS(-3.14);                         -- Returns 3.14
```

### ROUND
Rounds a number to specified decimal places.

```sql
SELECT ROUND(3.14159);                     -- Returns 3.0
SELECT ROUND(3.14159, 2);                  -- Returns 3.14
```

### CEIL / CEILING
Returns the smallest integer >= the number.

```sql
SELECT CEIL(3.14);                         -- Returns 4.0
SELECT CEILING(-3.14);                     -- Returns -3.0
```

### FLOOR
Returns the largest integer <= the number.

```sql
SELECT FLOOR(3.99);                        -- Returns 3.0
SELECT FLOOR(-3.14);                       -- Returns -4.0
```

### TRUNC / TRUNCATE
Truncates a number to specified decimal places (towards zero).

```sql
SELECT TRUNC(3.99);                        -- Returns 3.0
SELECT TRUNCATE(3.14159, 2);               -- Returns 3.14
```

### SQRT
Returns the square root.

```sql
SELECT SQRT(16);                           -- Returns 4.0
SELECT SQRT(2);                            -- Returns 1.4142...
```

### POWER / POW
Raises a number to a power.

```sql
SELECT POWER(2, 3);                        -- Returns 8.0
SELECT POW(10, 2);                         -- Returns 100.0
```

### MOD
Returns the remainder of division.

```sql
SELECT MOD(10, 3);                         -- Returns 1
```

### SIGN
Returns the sign of a number (-1, 0, or 1).

```sql
SELECT SIGN(-15);                          -- Returns -1
SELECT SIGN(0);                            -- Returns 0
SELECT SIGN(42);                           -- Returns 1
```

### EXP
Returns e raised to the specified power.

```sql
SELECT EXP(1);                             -- Returns 2.7183...
```

### LN
Returns the natural logarithm.

```sql
SELECT LN(2.718281828);                    -- Returns ~1
```

### LOG
Returns logarithm. With one argument, returns base-10 log. With two arguments, uses first as base.

```sql
SELECT LOG(10);                            -- Returns 1.0 (base 10)
SELECT LOG(10, 100);                       -- Returns 2.0 (log base 10 of 100)
```

### LOG10
Returns the base-10 logarithm.

```sql
SELECT LOG10(100);                         -- Returns 2.0
SELECT LOG10(1000);                        -- Returns 3.0
```

### LOG2
Returns the base-2 logarithm.

```sql
SELECT LOG2(8);                            -- Returns 3.0
```

### PI
Returns the value of pi.

```sql
SELECT PI();                               -- Returns 3.1416...
```

### RANDOM
Returns a random number between 0 and 1.

```sql
SELECT RANDOM();                           -- Returns random float 0-1
SELECT FLOOR(RANDOM() * 100);              -- Random integer 0-99
```

### SIN / COS / TAN
Trigonometric functions (input in radians).

```sql
SELECT SIN(0);                             -- Returns 0.0
SELECT COS(0);                             -- Returns 1.0
SELECT TAN(0);                             -- Returns 0.0
```

### GREATEST
Returns the largest value from a list.

```sql
SELECT GREATEST(1, 5, 3);                  -- Returns 5
SELECT GREATEST(price, min_price) FROM products;
```

### LEAST
Returns the smallest value from a list.

```sql
SELECT LEAST(1, 5, 3);                     -- Returns 1
SELECT LEAST(price, max_price) FROM products;
```

GREATEST and LEAST skip NULL arguments and return NULL only when every argument is NULL, wherever the call stands: `GREATEST(1, NULL, 3)` is 3, `LEAST(1, NULL, 3)` is 1, and `GREATEST(NULL, NULL)` is NULL. Among the other arguments they pick by the one sort order MIN, MAX and ORDER BY use.

## Date and Time Functions

### NOW / CURRENT_TIMESTAMP
Returns the current date and time.

```sql
SELECT NOW();                              -- Returns current timestamp
SELECT CURRENT_TIMESTAMP;                  -- Same as NOW()
```

### CURRENT_DATE
Returns the current date (at midnight UTC).

```sql
SELECT CURRENT_DATE;                       -- Returns today's date
```

### CURRENT_TIME
Returns the current time as a string in HH:MM:SS format.

```sql
SELECT CURRENT_TIME;                       -- Returns e.g. '14:30:45'
```

### DATE_TRUNC
Truncates a timestamp to specified precision.

```sql
SELECT DATE_TRUNC('year', '2024-03-15 10:30:45');    -- '2024-01-01T00:00:00Z'
SELECT DATE_TRUNC('month', '2024-03-15 10:30:45');   -- '2024-03-01T00:00:00Z'
SELECT DATE_TRUNC('day', NOW());                     -- Start of today
SELECT DATE_TRUNC('hour', NOW());                    -- Current hour
```

Supported units: `year`, `quarter`, `month`, `week`, `day`, `hour`, `minute`, `second`

### TIME_TRUNC
Truncates a timestamp to a duration interval.

```sql
SELECT TIME_TRUNC('15m', '2024-03-15 10:37:45');     -- '2024-03-15T10:30:00Z'
SELECT TIME_TRUNC('1h', '2024-03-15 10:37:45');      -- '2024-03-15T10:00:00Z'
SELECT TIME_TRUNC('1h', '1969-12-31 22:30:00');      -- '1969-12-31T22:00:00Z'
```

The result is the start of the interval holding the timestamp, intervals counted from 1970-01-01 UTC, so a timestamp before 1970 rounds down too.

Supported intervals: `ns`, `us`, `ms`, `s`, `m`, `h` (with numeric prefix, e.g., `15m`, `4h`)

### EXTRACT
Extracts a field from a timestamp. Uses SQL standard syntax.

```sql
SELECT EXTRACT(YEAR FROM '2024-03-15');              -- 2024
SELECT EXTRACT(MONTH FROM '2024-03-15');             -- 3
SELECT EXTRACT(DAY FROM '2024-03-15');               -- 15
SELECT EXTRACT(HOUR FROM '2024-03-15 14:30:00');     -- 14
SELECT EXTRACT(MINUTE FROM '2024-03-15 14:30:00');   -- 30
SELECT EXTRACT(SECOND FROM '2024-03-15 14:30:45');   -- 45
SELECT EXTRACT(DOW FROM '2024-03-15');               -- 5 (Friday, 0=Sunday)
SELECT EXTRACT(DOY FROM '2024-03-15');               -- 75 (day of year)
SELECT EXTRACT(WEEK FROM '2024-03-15');              -- 11 (ISO week)
SELECT EXTRACT(QUARTER FROM '2024-05-15');           -- 2
```

Supported fields: `YEAR`, `MONTH`, `DAY`, `HOUR`, `MINUTE`, `SECOND`, `MILLISECOND`, `MICROSECOND`, `DOW` (day of week, 0=Sunday), `ISODOW` (ISO day of week, 1=Monday), `DOY` (day of year), `WEEK`, `QUARTER`, `EPOCH`

### YEAR / MONTH / DAY
Shorthand functions to extract date parts.

```sql
SELECT YEAR('2024-03-15');                 -- Returns 2024
SELECT MONTH('2024-03-15');                -- Returns 3
SELECT DAY('2024-03-15');                  -- Returns 15
```

### HOUR / MINUTE / SECOND
Shorthand functions to extract time parts.

```sql
SELECT HOUR('2024-03-15 14:30:45');        -- Returns 14
SELECT MINUTE('2024-03-15 14:30:45');      -- Returns 30
SELECT SECOND('2024-03-15 14:30:45');      -- Returns 45
```

### DATE_ADD
Adds an interval to a timestamp.

```sql
-- DATE_ADD(timestamp, amount [, unit])
SELECT DATE_ADD('2024-03-15', 10);                   -- Add 10 days (default)
SELECT DATE_ADD('2024-03-15', 2, 'month');           -- Add 2 months
```

Supported units: `year`, `month`, `week`, `day`, `hour`, `minute`, `second`, `millisecond`, `microsecond`, and their plurals and abbreviations. A month clamps the day to the target month's last. A result outside years 0000 to 9999 is an error.

### DATE_SUB
Subtracts an interval from a timestamp.

```sql
SELECT DATE_SUB('2024-03-15', 10);                   -- Subtract 10 days
SELECT DATE_SUB('2024-03-15', 1, 'month');           -- Subtract 1 month
```

### DATEDIFF
Returns the difference between two dates in days.

```sql
SELECT DATEDIFF('2024-03-15', '2024-03-01');         -- Returns 14
```

### TO_CHAR
Formats a timestamp as a string.

```sql
SELECT TO_CHAR('2024-03-15 14:30:45', 'YYYY-MM-DD');         -- '2024-03-15'
SELECT TO_CHAR('2024-03-15 14:30:45', 'DD MON YYYY');        -- '15 MAR 2024'
SELECT TO_CHAR('2024-03-15 14:30:45', 'HH24:MI:SS');         -- '14:30:45'
```

Format patterns:
- `YYYY` - 4-digit year
- `YY` - 2-digit year
- `MM` - Month as 01-12
- `MON` - Abbreviated month (JAN, FEB, ...)
- `MONTH` - Full month name
- `DD` - Day of month (01-31)
- `DY` - Abbreviated day name (SUN, MON, ...)
- `DAY` - Full day name
- `HH24` - Hour (00-23)
- `HH` or `HH12` - Hour (01-12)
- `MI` - Minutes (00-59)
- `SS` - Seconds (00-59)

## Conversion Functions

### CAST
Converts a value from one type to another.

```sql
SELECT CAST('123' AS INTEGER);             -- Returns 123
SELECT CAST(3.14 AS INTEGER);              -- Returns 3
SELECT CAST(42 AS TEXT);                   -- Returns '42'
SELECT CAST('true' AS BOOLEAN);            -- Returns true
SELECT CAST('2024-03-15' AS TIMESTAMP);    -- Returns timestamp
```

Supported types: `INTEGER`/`INT`, `FLOAT`/`REAL`/`DOUBLE`, `TEXT`/`STRING`/`VARCHAR`, `BOOLEAN`/`BOOL`, `TIMESTAMP`/`DATETIME`/`DATE`, `JSON`, `VECTOR(N)`

### COALESCE
Returns the first non-NULL value.

```sql
SELECT COALESCE(NULL, NULL, 'default');    -- Returns 'default'
SELECT COALESCE(nickname, first_name, 'Anonymous') FROM users;
```

### NULLIF
Returns NULL if two values are equal, otherwise returns the first value.

```sql
SELECT NULLIF(10, 10);                     -- Returns NULL
SELECT NULLIF(10, 20);                     -- Returns 10
```

### IFNULL
Returns the second value if the first is NULL.

```sql
SELECT IFNULL(NULL, 'default');            -- Returns 'default'
SELECT IFNULL(nickname, 'No nickname') FROM users;
```

### IIF
Inline conditional (if-then-else).

```sql
-- IIF(condition, true_value, false_value)
SELECT IIF(5 > 3, 'yes', 'no');            -- Returns 'yes'
SELECT IIF(quantity > 0, 'In Stock', 'Out of Stock') FROM products;
```

The condition is read by the rule every condition follows, given in [Conditions]({% link _docs/sql-features/operators-expressions.md %}#conditions): `TRUE`, or an INTEGER that is not zero, gives the second argument; `FALSE`, zero or `NULL` gives the third; any other type is an error.

### TYPEOF
Returns the data type name of a value.

```sql
SELECT TYPEOF(123);                        -- Returns 'INTEGER'
SELECT TYPEOF(3.14);                       -- Returns 'FLOAT'
SELECT TYPEOF('hello');                    -- Returns 'TEXT'
SELECT TYPEOF(true);                       -- Returns 'BOOLEAN'
SELECT TYPEOF(NULL);                       -- Returns 'NULL'
```

## JSON Functions

Stoolap provides comprehensive JSON support for storing and querying JSON data.

### JSON_EXTRACT
Extracts a value from JSON using a path expression.

```sql
-- JSON_EXTRACT(json, path)
SELECT JSON_EXTRACT('{"name": "Alice", "age": 30}', '$.name');    -- 'Alice'
SELECT JSON_EXTRACT('{"user": {"email": "a@b.com"}}', '$.user.email');
SELECT JSON_EXTRACT('{"items": [1, 2, 3]}', '$.items[0]');        -- 1
SELECT JSON_EXTRACT('{"m": [[1, 2], [3, 4]]}', '$.m[1][0]');      -- 3
```

A path starts at `$` (which may be left out) and names object members with `.name` and array elements with `[n]`. A path that does not parse gives NULL here; the functions that change a document refuse it with an error naming the path.

### JSON_SET / JSON_INSERT / JSON_REPLACE / JSON_REMOVE
Return the document changed at one or more paths. Paths are applied in order, each to the document the one before it left.

```sql
-- JSON_SET(json, path, value [, path, value ...]): replace or create
SELECT JSON_SET('{"a": 1}', '$.a', 2);                -- '{"a":2}'
SELECT JSON_SET('{"a": 1}', '$.b', 'x');              -- '{"a":1,"b":"x"}'
SELECT JSON_SET('[1, 2]', '$[2]', 3);                 -- '[1,2,3]'

-- JSON_INSERT: only where nothing is; JSON_REPLACE: only where something is
SELECT JSON_INSERT('{"a": 1}', '$.a', 2, '$.b', 3);   -- '{"a":1,"b":3}'
SELECT JSON_REPLACE('{"a": 1}', '$.a', 2, '$.b', 3);  -- '{"a":2}'

-- JSON_REMOVE(json, path [, path ...])
SELECT JSON_REMOVE('{"a": 1, "b": 2}', '$.a');        -- '{"b":2}'
SELECT JSON_REMOVE('[1, 2, 3]', '$[1]');              -- '[1,3]'

UPDATE users SET profile = JSON_SET(profile, '$.verified', true) WHERE id = 7;
```

- A missing object member is created; an array index one past the end appends. A path whose parent is missing, or is not an object (for `.name`) or an array (for `[n]`), leaves the document as it was. The path `$` is the whole document: `JSON_SET` and `JSON_REPLACE` replace it, `JSON_REMOVE` refuses it.
- Values map by type: INTEGER and FLOAT to a number, TEXT to a string, BOOLEAN to `true`/`false`, NULL to `null`, TIMESTAMP to a string, and a JSON value (a JSON column, `JSON_ARRAY`, `JSON_OBJECT`, `CAST(... AS JSON)`) as JSON, not as a quoted string.
- A NULL document or path gives NULL. A document that is not valid JSON, or a path that does not parse, is an error.
- The result is written compactly, with an object's members in name order.

### JSON_TYPE / JSON_TYPEOF
Returns the type of a JSON value.

```sql
SELECT JSON_TYPE('{"a": 1}');              -- 'object'
SELECT JSON_TYPE('[1, 2, 3]');             -- 'array'
SELECT JSON_TYPEOF('"hello"');             -- 'string'
SELECT JSON_TYPEOF('123');                 -- 'number'
SELECT JSON_TYPEOF('true');                -- 'boolean'
SELECT JSON_TYPEOF('null');                -- 'null'
```

### JSON_VALID
Checks if a string is valid JSON.

```sql
SELECT JSON_VALID('{"a": 1}');             -- Returns 1 (true)
SELECT JSON_VALID('not json');             -- Returns 0 (false)
```

### JSON_KEYS
Returns the keys of a JSON object as a JSON array.

```sql
SELECT JSON_KEYS('{"a": 1, "b": 2, "c": 3}');   -- '["a","b","c"]'
```

### JSON_ARRAY_LENGTH
Returns the number of elements in a JSON array.

```sql
SELECT JSON_ARRAY_LENGTH('[1, 2, 3, 4, 5]');   -- 5
```

### JSON_ARRAY
Creates a JSON array from values.

```sql
SELECT JSON_ARRAY(1, 2, 3);                -- '[1,2,3]'
SELECT JSON_ARRAY('a', 'b', 'c');          -- '["a","b","c"]'
```

### JSON_OBJECT
Creates a JSON object from key-value pairs.

```sql
SELECT JSON_OBJECT('name', 'Alice', 'age', 30);   -- '{"age":30,"name":"Alice"}'
```

## Hash Functions

Stoolap provides cryptographic hash functions and checksums for data integrity, deduplication, and fingerprinting.

All hash functions accept any data type as input (converted to its string representation before hashing) and return NULL for NULL input.

### MD5
Returns the MD5 hash of the input as a 32-character lowercase hex string.

```sql
SELECT MD5('hello');                           -- Returns '5d41402abc4b2a76b9719d911017c592'
SELECT MD5(42);                                -- Returns 'a1d0c6e83f027327d8461063f4ac58a6'
SELECT MD5(name) FROM users;
```

### SHA1
Returns the SHA-1 hash of the input as a 40-character lowercase hex string.

```sql
SELECT SHA1('hello');                          -- Returns 'aaf4c61ddcc5e8a2dabede0f3b482cd9aea9434d'
SELECT SHA1(email) FROM users;
```

### SHA256
Returns the SHA-256 hash of the input as a 64-character lowercase hex string.

```sql
SELECT SHA256('hello');                        -- Returns '2cf24dba5fb0a30e26e83b2ac5b9e29e...'
SELECT SHA256(CONCAT(salt, password)) FROM credentials;
```

### SHA384
Returns the SHA-384 hash of the input as a 96-character lowercase hex string.

```sql
SELECT SHA384('hello');                        -- Returns '59e1748777448c69de6b800d7a33bbfb...'
```

### SHA512
Returns the SHA-512 hash of the input as a 128-character lowercase hex string.

```sql
SELECT SHA512('hello');                        -- Returns '9b71d224bd62f3785d96d46ad3ea3d73...'
```

### CRC32
Returns the CRC32 checksum of the input as an integer.

```sql
SELECT CRC32('hello');                         -- Returns 907060870
SELECT CRC32(name) FROM users;
```

Note: CRC32 is a non-cryptographic checksum suitable for data integrity checks, not for security purposes.

## Vector Functions

Stoolap provides functions for computing distances between vectors and inspecting vector values. These are used with the `VECTOR(N)` data type for similarity search. See [Vector Search]({% link _docs/data-types/vector-search.md %}) for complete documentation.

### VEC_DISTANCE_L2
Computes the Euclidean (L2) distance between two vectors.

```sql
-- VEC_DISTANCE_L2(vector_a, vector_b)
SELECT VEC_DISTANCE_L2(embedding, '[0.1, 0.2, 0.3]') AS dist FROM items;

-- k-nearest neighbor search
SELECT id, VEC_DISTANCE_L2(embedding, '[0.1, 0.2, 0.3]') AS dist
FROM items ORDER BY dist LIMIT 10;
```

Returns a FLOAT value. Both arguments must have the same number of dimensions.

### VEC_DISTANCE_COSINE
Computes the cosine distance (1 - cosine similarity) between two vectors.

```sql
-- VEC_DISTANCE_COSINE(vector_a, vector_b)
SELECT VEC_DISTANCE_COSINE(embedding, '[0.1, 0.2, 0.3]') AS dist FROM items;
```

Returns 0.0 for identical directions, 1.0 for orthogonal vectors, 2.0 for opposite directions. Returns 1.0 if either vector is a zero vector.

### VEC_DISTANCE_IP
Computes the negative inner product distance (-dot product) between two vectors.

```sql
-- VEC_DISTANCE_IP(vector_a, vector_b)
SELECT VEC_DISTANCE_IP(embedding, '[0.1, 0.2, 0.3]') AS dist FROM items;
```

### VEC_DIMS
Returns the number of dimensions in a vector.

```sql
SELECT VEC_DIMS(embedding) FROM items WHERE id = 1;  -- Returns 384
```

### VEC_NORM
Returns the L2 norm (magnitude) of a vector.

```sql
SELECT VEC_NORM(embedding) FROM items WHERE id = 1;  -- Returns 1.0 for normalized vectors
```

### VEC_TO_TEXT
Converts a vector to its text representation.

```sql
SELECT VEC_TO_TEXT(embedding) FROM items WHERE id = 1;  -- Returns '[0.1, 0.2, 0.3, ...]'
```

### EMBED

> **Requires:** `--features semantic`

Converts text into a 384-dimensional semantic embedding vector using the built-in all-MiniLM-L6-v2 sentence-transformer model. The model runs in pure Rust and is automatically downloaded on first use.

```sql
-- Generate an embedding from text
SELECT EMBED('How to reset my password');

-- Insert with auto-generated embedding
INSERT INTO docs (content, embedding)
VALUES ('Hello world', EMBED('Hello world'));

-- Semantic search
SELECT content,
       VEC_DISTANCE_COSINE(embedding, EMBED('greeting')) AS dist
FROM docs ORDER BY dist LIMIT 5;
```

Returns a `VECTOR(384)` value. Accepts TEXT, INTEGER, or FLOAT arguments. Returns NULL for NULL input. See [Semantic Search]({% link _docs/data-types/semantic-search.md %}) for complete documentation.

## Utility Functions

### VERSION
Returns the Stoolap version string.

```sql
SELECT VERSION();                          -- Returns version info
```

### SLEEP
Pauses execution for a specified number of seconds.

```sql
SELECT SLEEP(1);                           -- Pauses for 1 second, returns 0
SELECT SLEEP(0.5);                         -- Pauses for 500ms
```

### CURRENT_TRANSACTION_ID
Returns the id of the open explicit transaction as an INTEGER, and NULL for a statement run outside one (autocommit). It is evaluated once per statement, so every row a statement writes gets the same id, and every clause of a statement reads the same id: its WHERE, its SELECT list, an aggregate's argument and FILTER, HAVING, ORDER BY, a window, a join's ON and its subqueries.

```sql
BEGIN;
INSERT INTO audit (id, txn) VALUES (1, CURRENT_TRANSACTION_ID());
UPDATE t SET last_txn = CURRENT_TRANSACTION_ID() WHERE id = 7;
SELECT MAX(CURRENT_TRANSACTION_ID()) FROM t;  -- the open transaction's id
COMMIT;

SELECT CURRENT_TRANSACTION_ID();           -- NULL outside a transaction
```

Inside a transaction from the Rust API (`db.begin()`) it returns the same id as `tx.id()`. It also works in statements run through a C API transaction (`stoolap_begin`).

## Example Queries

### Data Cleaning
```sql
SELECT
    id,
    TRIM(UPPER(name)) AS clean_name,
    COALESCE(email, 'no-email@example.com') AS email,
    IFNULL(phone, 'N/A') AS phone
FROM customers;
```

### Date Analysis
```sql
SELECT
    DATE_TRUNC('month', order_date) AS month,
    COUNT(*) AS orders,
    ROUND(SUM(total), 2) AS revenue
FROM orders
WHERE order_date >= DATE_SUB(NOW(), 12, 'month')
GROUP BY DATE_TRUNC('month', order_date)
ORDER BY month;
```

### JSON Processing
```sql
SELECT
    id,
    JSON_EXTRACT(metadata, '$.category') AS category,
    JSON_EXTRACT(metadata, '$.tags[0]') AS first_tag,
    JSON_ARRAY_LENGTH(metadata, '$.tags') AS tag_count
FROM products
WHERE JSON_VALID(metadata) = 1;
```

### Conditional Logic
```sql
SELECT
    product_name,
    price,
    IIF(quantity > 0, 'In Stock', 'Out of Stock') AS availability,
    GREATEST(price * 0.9, min_price) AS sale_price
FROM products;
```

### Data Fingerprinting
```sql
SELECT
    id,
    MD5(CONCAT(name, email, phone)) AS record_hash
FROM customers;
```

## Performance Notes

- Scalar functions execute for each row; consider filtering first to reduce row count
- Using functions in WHERE clauses may prevent index usage
- JSON functions parse JSON on each call; consider storing frequently accessed values in regular columns
