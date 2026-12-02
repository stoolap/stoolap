Databases written by releases from before a table stored years 0000 to
9999, read by tests/persistence/timestamp_nanos_fixture_test.rs. Their
TIMESTAMP columns hold nanoseconds since the epoch, which reach from
1677-09-21 00:12:43.145224192 to 2262-04-11 23:47:16.854775807. The current
build stores nanoseconds from 1680-01-01 up to 2254-01-01 and whole
microseconds outside, in another form, so it cannot write these files, and
a time of theirs outside that window with digits below a microsecond is
one it does not store.

The databases of each release are directories of one ustar archive,
v051.tar, v042.tar, v040.tar and v035.tar, made from the program's output as

    tar --format=ustar --sort=name --owner=0 --group=0 --numeric-owner \
        --mtime=@0 -cf v051.tar -C <out> .

and read back by the test. `tar tf v051.tar` lists them.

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
digits_deleted_logged
    digits_sealed, then rows 1 and 3 deleted in the log alone; from
    generator_more_v051.rs.txt, run the same way.
default_unused
    ts TIMESTAMP DEFAULT '2254-01-01 00:00:00.000000001' and row 1 at
    2024-01-01 sealed: no row reads the default; from
    generator_default_unused_v051.rs.txt, run the same way.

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
v4_wrapped_bound
    2840-01-01 and 2260-01-01 sealed in one volume, then row 1 deleted and
    a second checkpoint: the volume's upper bound is the wrapped
    2255-06-13 00:25:26.290448384, and that release finds row 2 with
    ts >= '2255-06-13 00:25:26.290448384'. From generator_bound_v042.rs.txt,
    run the same way.
v4_default_deleted_logged
    row 1 sealed with k TEXT, then in the log alone ts added with DEFAULT
    '2254-01-01 00:00:00.000000001', row 1 deleted, row 2 written with ts
    2024-01-01, and k changed to INTEGER, which leaves the volume for a
    later build to rewrite. From generator_default_deleted_v042.rs.txt, run
    the same way.
v4_default_hidden
    row 1 sealed with note alone, then in the log alone ts added with
    DEFAULT '2254-01-01 00:00:00.000000001' and row 1 given ts 2024-01-01:
    the volume's copy reads the default and the logged one hides it. From
    generator_default_hidden_v042.rs.txt, run the same way.
v4_default_hidden_apart
    the same with rows 2 to 5 logged after, so the copy that hides row 1
    seals into a volume a compaction does not batch with the first. From
    generator_default_hidden_apart_v042.rs.txt, run the same way.
v4_text_changed_back, v4_text_row_deleted
    v4_text_now_timestamp, then what that release can do about row 1: the
    column changed back with MODIFY COLUMN k TEXT, or the row deleted, and
    a second checkpoint. An UPDATE of such a row fails in that release
    with "type mismatch in column 'k': expected Timestamp, got Text", and
    UPDATE t SET k = TIME_TRUNC('1us', k) WHERE k < '1680-01-01' OR
    k >= '2254-01-01' changes no row.

v040: release v0.4.0 (commit 9134f441), program generator_v040.rs.txt run
the same way. That release backs up and logs a row written before ADD
COLUMN ... DEFAULT without a cell for the column; the row takes the
default when it is sealed. Each table t holds row 1 from before the
column ts was added and row 2 with a NULL of its own.

absent_digits_logged, absent_whole_logged
    both rows in the log alone, the default
    '2254-01-01 00:00:00.000000001' or '2300-01-01'.
backup_absent_digits, backup_absent_whole
    the same with PRAGMA SNAPSHOT before any seal, then both rows deleted,
    row 9 inserted with ts 2024-06-01 and sealed: the backup holds the two
    rows, row 1 without a cell for ts.
renamed_once
    column a with DEFAULT '2254-01-01 00:00:00.000000001', row 1 given
    2024-01-01 and sealed, then a renamed b and sealed again. From
    generator_rename_v040.rs.txt, run the same way.

v035: release v0.3.5 (commit 0e0ff33d), program generator_v035.rs.txt run
the same way. That release keeps a table in snapshots, with no value of a
DEFAULT in the snapshot's schema, and a row from before ADD COLUMN holds
no cell for the column. Each database ends with statements in the log
alone, the process gone unclosed.

absent_digits_snapshot, absent_whole_snapshot
    row 1 written, ts added with DEFAULT '2254-01-01 00:00:00.000000001'
    or '2300-01-01', PRAGMA SNAPSHOT, then column x added in the log.
digits_snapshot
    ts with 2262-04-11 23:47:16.854775807 in row 1 and 2024-01-01 in
    row 2, PRAGMA SNAPSHOT.
float_spaced_snapshot
    row 1 written, f FLOAT added with DEFAULT ' 1 ', which v0.3.5 reads
    as NULL, PRAGMA SNAPSHOT, then x added in the log. From
    generator_float_v035.rs.txt, run the same way.
