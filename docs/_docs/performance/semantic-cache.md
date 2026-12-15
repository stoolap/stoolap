---
layout: doc
title: Semantic Query Cache
category: Performance
order: 3
---

# Semantic Query Cache

Stoolap implements semantic query caching, an intelligent result caching system that can answer new queries by filtering cached results from previous queries. This goes beyond simple query result caching by understanding the relationship between queries.

## Overview

Traditional query caches require exact query matches. Semantic caching understands when a new query is a subset of a cached query and can filter the cached results instead of re-executing against storage.

## How It Works

### Predicate Subsumption

When Query A caches results, and Query B has a stricter predicate that is a subset of Query A's predicate, Stoolap can answer Query B by filtering the cached results.

The filter uses the table's column types just as a scan does. For example, when `flag` is a `BOOLEAN`, `flag IS DISTINCT FROM 'junk'` compares against NULL because `'junk'` is not a valid boolean. A row with a NULL `flag` does not pass this filter.

### Example

```sql
-- Query 1: First execution scans the table
SELECT * FROM orders WHERE amount > 100;
-- Result: 5,000 rows cached

-- Query 2: Semantic cache hit!
-- The predicate (amount > 500) is stricter than (amount > 100)
SELECT * FROM orders WHERE amount > 500;
-- Filters cached 5,000 rows to return 1,000 rows
-- No storage access needed!
```

## Supported Subsumption Patterns

| Pattern | Cached Query | New Query | Result |
|---------|--------------|-----------|--------|
| **Range Tightening** | `col > 100` | `col > 200` | Cache hit |
| **Range Tightening** | `col < 100` | `col < 50` | Cache hit |
| **AND Strengthening** | `col = 'A'` | `col = 'A' AND x > 5` | Cache hit |
| **IN List Subset** | `id IN (1,2,3,4,5)` | `id IN (2,3)` | Cache hit |
| **BETWEEN Narrowing** | `BETWEEN 30 AND 70` | `BETWEEN 40 AND 60` | Cache hit |
| **Equality to Range** | `col > 0` | `col = 50` | Cache hit |

## Cache Behavior

### Cache Keys

Queries are cached per table with these components:
- Table name
- Selected columns
- Predicate structure

Constant comparisons in cache keys use the same SQL comparison rules as the query. For example, `DATE '2024-01-01'` and `TIMESTAMP '2024-01-01 00:00:00'` compare as the same instant, not as different strings.

### Automatic Invalidation

The cache is automatically invalidated when data changes:
- INSERT operations
- UPDATE operations
- DELETE operations
- TRUNCATE operations

```sql
-- Query caches results
SELECT * FROM products WHERE price > 100;

-- INSERT invalidates the cache for 'products' table
INSERT INTO products VALUES (101, 'New Product', 150.00);

-- Next query must re-execute (cache miss)
SELECT * FROM products WHERE price > 100;
```

### Cache Limits

| Setting | Default | Description |
|---------|---------|-------------|
| Entries per table | 64 | Maximum cached queries per table |
| Rows per entry | 10,000 | A read the cache may keep reads its answer ahead up to 10,001 rows: an answer within 10,000 rows is kept, whatever the table's size; a longer one is returned as it is read and not kept, and an error past its first 10,001 rows comes while its rows are read, not from the query call. A query's own answer is read ahead even when the application reads only its first rows. A subquery, view, derived table or join side the query may stop reading early normally does not read ahead, but can use an existing entry. |
| Rows in all | 1,000,000 | Past it, the least recently used entries of any table go, the one written to included |
| TTL | 5 minutes | Time-to-live for cached results |
| Eviction | LRU | Least-recently-used eviction policy |

One exception is a derived table on the probe side of an equality hash join when the outer query has a `LIMIT` of 1 to 100 and its `OFFSET` is zero or omitted. A plain `SELECT *` from one table can read ahead on a miss if its `WHERE` cannot fail on any row and the table's estimated row count is at most 10,000. This limits the extra work on a miss; the entry still depends on the actual answer size. The extra rows are read before the first joined row is returned and count toward the statement timeout.

## When Semantic Caching Helps

Best scenarios for semantic caching:
- **Drill-down queries**: Starting with broad filters, then narrowing
- **Dashboard queries**: Similar queries with different filter values
- **Range queries**: Successive queries on ranges
- **Exploratory analysis**: Progressively filtering data
- **Joins with a fixed side filter**: A join reads a table side whose own conditions are literals, such as `o.id < 300` in `SELECT p.id, o.id FROM products p JOIN orders o ON o.qty = p.id WHERE o.id < 300`, through the same cache as `SELECT * FROM orders WHERE id < 300`. A side whose conditions hold a parameter or a subquery is read from the table.

## When Caching Doesn't Apply

Cache misses occur when:
- Predicate is not a strict subset
- Query has different columns selected
- Table was modified since caching
- Cache entry expired (TTL)
- Cache is full and entry was evicted
- The earlier answer had more than 10,000 rows, so it was not kept

## Example Use Case

Consider an analytics dashboard showing orders:

```sql
-- Initial dashboard load: scan full table
SELECT * FROM orders WHERE order_date >= '2024-01-01';
-- Caches 8,000 orders

-- User filters to specific status: cache hit!
SELECT * FROM orders WHERE order_date >= '2024-01-01' AND status = 'pending';
-- Filters cached results, returns 800 orders

-- User narrows date range: cache hit!
SELECT * FROM orders WHERE order_date >= '2024-06-01' AND status = 'pending';
-- Filters cached results, returns 200 orders

-- User changes to different status: cache hit!
SELECT * FROM orders WHERE order_date >= '2024-01-01' AND status = 'shipped';
-- Filters cached results from first query
```

## Performance Impact

Semantic caching provides significant speedups when:
- Base query is expensive (large table scan)
- Follow-up queries filter the same data
- Data changes infrequently between queries

Typical impact:
- Cache hits can avoid storage access and reduce latency significantly
- Particularly effective for large result sets being filtered down
- Measure with `EXPLAIN ANALYZE` on your dataset to validate expected gains

## Best Practices

1. **Order queries from broad to narrow**: Cache broad results first
2. **Use consistent column selections**: Same columns enable cache reuse
3. **Be aware of cache invalidation**: Writes invalidate relevant caches
4. **Consider query patterns**: Design queries to maximize cache hits

## Monitoring

Currently, cache statistics are not exposed through SQL. Cache behavior is internal to the query executor.
