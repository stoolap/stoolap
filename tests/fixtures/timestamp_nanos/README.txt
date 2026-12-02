Databases written by releases from before a table stored years 0000 to
9999, read by tests/persistence/timestamp_nanos_fixture_test.rs. Their
TIMESTAMP columns hold nanoseconds since the epoch, which reach from
1677-09-21 00:12:43.145224192 to 2262-04-11 23:47:16.854775807. The current
build stores nanoseconds from 1680-01-01 up to 2254-01-01 and whole
microseconds outside, in another form, so it cannot write these files, and
a time of theirs outside that window with digits below a microsecond is
one it does not store.

v051: release v0.5.1 (commit 5cd154a0), program generator_v051.rs.txt
placed at examples/upgrade_fixture.rs and run as

    cargo run --example upgrade_fixture -- <out>

db.lock files were left out. Each database holds one table t. Those named
*_logged end with rows in the log alone, the process gone unclosed.

whole_sealed, whole_logged
    ts with an index and times at both ends of what nanoseconds reach, all
    whole microseconds, out of id order:
        1  2024-01-01 00:00:00.123456789
        2  1677-09-21 00:12:43.145225
        3  2262-04-11 23:47:16.854775
        4  1678-06-01 12:00:00
        5  2261-12-31
        6  1679-12-31 23:59:59.999999
        7  2254-01-01
        8  NULL
digits_sealed, digits_logged
    rows 2262-04-11 23:47:16.854775807, 2024-01-01 and
    1677-09-21 00:12:43.145224192: the last and the first nanosecond.
digits_rounded
    digits_sealed, then
        UPDATE t SET ts = TIME_TRUNC('1us', ts)
        WHERE ts < '1680-01-01' OR ts >= '2254-01-01'
    and a second checkpoint. That release answered
    2262-04-11 23:47:16.854775 and 1677-09-21 00:12:43.145225 afterwards.
    The first volume still holds the two rows as they were.
digits_rounded_logged
    the same with the UPDATE in the log alone.
digits_deleted
    digits_sealed without its index, then the two rows deleted and a
    second checkpoint.
default_digits
    row 1 sealed, then ADD COLUMN ts TIMESTAMP DEFAULT
    '2254-01-01 00:00:00.000000001': row 1 reads the default from the
    schema.
default_whole
    the same with DEFAULT '2254-01-01 00:00:00.000001', then row 2, which
    takes the default as a cell, sealed.
leap_edge_logged
    2253-12-31 23:59:60.000000001 in the log, which that release kept as a
    leap second: it folds to a time outside the window with a digit below
    a microsecond.
leap_logged
    2253-12-31 23:59:60.5 and 2016-12-31 23:59:60.5 in the log.
backup_digits, backup_whole
    the rows of digits_sealed and of whole_sealed sealed, PRAGMA SNAPSHOT,
    then every row deleted, row 9 at 2024-06-01 inserted and sealed: the
    backup holds the rows, the database row 9.

v042: release v0.4.2 (commit d2bf2b10), whose volumes are V4 files, program
generator_v042.rs.txt run the same way.

v4_whole
    1600-01-01, 1679-01-01, 2200-01-01 and 1679-06-01 sealed. That release
    wrote 1600-01-01, which nanoseconds do not hold, as
    2184-07-20 23:34:33.709551616, in the cell and as the column's lower
    bound, so the bounds lie inside 1680-01-01 to 2254-01-01 while two
    cells do not.
v4_digits
    1600-01-01, 1679-01-01 00:00:00.000000001 and 2200-01-01 sealed: the
    same wrong bounds over a cell with a digit below a microsecond.
v4_timestamp_now_text
    k TIMESTAMP with 2254-01-01 00:00:00.000000001 and 2024-01-01 sealed,
    then MODIFY COLUMN k TEXT, which that release did not write to the
    volume.
v4_text_now_timestamp
    k TEXT with the same two times as text sealed, then MODIFY COLUMN k
    TIMESTAMP.

The rest come from generator_more_v042.rs.txt, run the same way.

v4_two_tables
    the tables of v4_timestamp_now_text and of v4_text_now_timestamp, named
    a and b, in one database.
backup_text_now_timestamp
    k TEXT with 2254-01-01 00:00:00.000000001 in a row not yet sealed,
    MODIFY COLUMN k TIMESTAMP, which that release applied to the schema
    alone, then PRAGMA SNAPSHOT: the backup holds the text under a
    TIMESTAMP schema. Then the row deleted, row 9 at 2024-06-01 inserted
    and sealed.
backup_wrapped_vol
    ts TIMESTAMP with 2840-01-01 in a row not yet sealed, PRAGMA SNAPSHOT,
    then the row sealed, deleted, and row 9 inserted and sealed. The backup
    holds 2840-01-01. Beside it stands snapshot-<time>.vol, copied by hand
    from the volume file that release writes for a table of that one row
    (program generator_wrapped_source_v042.rs.txt, three statements: the
    table, the row, PRAGMA CHECKPOINT): its cell is
    2255-06-13 00:25:26.290448384, what that release's volume
    writer makes of a time nanoseconds do not hold. That release leaves
    such a file beside a snapshot it loads as a volume.
v4_text_changed_back, v4_text_row_deleted
    v4_text_now_timestamp, then what that release can do about row 1: the
    column changed back with MODIFY COLUMN k TEXT, or the row deleted, and
    a second checkpoint. An UPDATE of such a row fails in that release
    with "type mismatch in column 'k': expected Timestamp, got Text", and
    UPDATE t SET k = TIME_TRUNC('1us', k) WHERE k < '1680-01-01' OR
    k >= '2254-01-01' changes no row.
