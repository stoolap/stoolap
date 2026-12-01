Databases written by a build from before a table stored years 0000 to 9999,
read by tests/persistence/timestamp_nanos_fixture_test.rs. Their TIMESTAMP
columns hold nanoseconds since the epoch at both ends of the range an i64
of them reaches. The current build cannot write them: outside 1680-01-01 to
2254-01-01 it stores whole microseconds, in another form.

Generator: commit ec0e44ba, program generator.rs.txt placed at
examples/timestamp_nanos_fixture.rs and run as

    cargo run --release --example timestamp_nanos_fixture -- <out>

db.lock files were left out.

Both databases hold table e (id INTEGER PRIMARY KEY, ts TIMESTAMP) with an
index e_ts on ts and the rows, their times out of id order so
that neither column is sorted

    1  2024-01-01 00:00:00.123456789
    2  1677-09-21 00:12:43.145224192   the first nanosecond
    3  2262-04-11 23:47:16.854775807   the last nanosecond
    4  1678-06-01 12:00:00
    5  2261-12-31 00:00:00
    6  1679-12-31 23:59:59.999999999
    7  2254-01-01 00:00:00.000000001
    8  NULL

and table n, the same shape with an index n_ts, whose rows all lie in
1680-01-01 to 2254-01-01:

    1  2024-01-01 00:00:00.123456789
    2  1680-01-01 00:00:00.000000001
    3  2253-12-31 23:59:59.999999999

1. strips_sealed: both tables sealed into volumes with their side files by
   PRAGMA CHECKPOINT, then closed.
2. strips_logged: the same statements, the process ended without closing,
   so the rows are in the log alone.

v051 holds databases written by release v0.5.1 (commit 5cd154a0), program
generator_v051.rs.txt placed at examples/upgrade_fixture.rs and run as

    cargo run --example upgrade_fixture -- <out>

Each holds one table t. Those named *_logged end with rows in the log
alone, the process gone unclosed.

3. unique_sealed: ts TIMESTAMP UNIQUE, rows 2254-01-01 00:00:00.000000001
   and .000000002 in one volume. Whole microseconds make them one key.
4. unique_two_volumes: the same rows, one volume each.
5. unique_logged: the same rows in the log alone.
6. unique_sealed_and_logged: the first row in a volume, the second in the
   log.
7. check_sealed, check_logged: ts CHECK (ts > TIMESTAMP '2260-01-01') and
   the row 2260-01-01 00:00:00.000000001, which passes by its last digit.
8. default_sealed: row 1 sealed, then ADD COLUMN ts TIMESTAMP DEFAULT
   '2254-01-01 00:00:00.000000001', then row 2, which takes the default,
   sealed. Row 1 reads the default from the schema, row 2 from its cell.
9. indexed_sealed: an index on ts and the rows 2254-01-02, 2024-01-01 and
   2254-01-03 00:00:00.000000007 in one volume with its side file.
10. leap_edge_logged: 2253-12-31 23:59:60.000000001, 2253-12-31 23:59:60.5
    and 2016-12-31 23:59:60.5 in the log, which that release kept as leap
    seconds. The first folds to a time outside the window with a digit
    below a microsecond.

backup_sealed and backup_colliding, also under v051, come from
generator_backup_v051.rs.txt, run the same way: ts TIMESTAMP UNIQUE, rows
sealed, PRAGMA SNAPSHOT, then every row deleted and sealed, so the rows
are in the backup alone. backup_sealed holds 2254-01-01 00:00:00.000000001
and 2024-01-01, backup_colliding the two times one nanosecond apart.

v042 holds databases written by release v0.4.2 (commit d2bf2b10), whose
volumes are V4 files, program generator_v042.rs.txt run the same way.

11. v4_wrapped_bounds: 1600-01-01, 1679-01-01 00:00:00.000000001,
    2200-01-01 and 1679-06-01 sealed. That release wrote 1600-01-01, which
    nanoseconds do not hold, as 2184-07-20 23:34:33.709551616, in the cell
    and as the column's lower bound, so the bounds lie inside 1680-01-01 to
    2254-01-01 while two cells do not.
12. v4_timestamp_now_text: k TIMESTAMP with 2254-01-01 00:00:00.000000001
    and 2024-01-01 sealed, then MODIFY COLUMN k TEXT, which that release
    did not write to the volume.
13. v4_text_now_timestamp: k TEXT with the same two times as text sealed,
    then MODIFY COLUMN k TIMESTAMP.
