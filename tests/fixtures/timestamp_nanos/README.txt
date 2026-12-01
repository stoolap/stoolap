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
