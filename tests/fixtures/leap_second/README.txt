Databases written by a build from before a TIMESTAMP held no leap second,
read by tests/persistence/leap_second_fixture_test.rs. The current build
cannot write them: it reads second 60 as the next minute, and marks every
log record it writes as written under that rule.

Generator: commit ec0e44ba. Each process ended without closing, so every
change is in the log alone. The db.lock files were left out.

1. logged_leap, by generator.rs.txt placed at
   examples/leap_second_fixture.rs and run as
   cargo run --release --example leap_second_fixture -- <out>

       CREATE TABLE a (id INTEGER PRIMARY KEY, ts TIMESTAMP)
       INSERT INTO a VALUES (1, '2016-12-31 23:59:60.5')
       ALTER TABLE a MODIFY COLUMN ts TEXT
       CREATE TABLE b (id INTEGER PRIMARY KEY, ts TIMESTAMP UNIQUE)
       INSERT INTO b VALUES (1, '2016-12-31 23:59:60.5'), (2, '2017-01-01 00:00:00.5')

   The build that wrote it read, before it ended:

       SELECT ts FROM a                           2016-12-31T23:59:60.500+00:00
       SELECT CAST(ts AS TEXT) FROM b ORDER BY id 2016-12-31T23:59:60.500+00:00
                                                  2017-01-01T00:00:00.500+00:00

The next two are by generator_retyped.rs.txt placed at
examples/retyped_leap_fixture.rs and run as
cargo run --example retyped_leap_fixture -- <out>

2. text_timestamp_text: a TEXT column changed to TIMESTAMP and back.

       CREATE TABLE a (id INTEGER PRIMARY KEY, s TEXT)
       INSERT INTO a VALUES (1, '2016-12-31 23:59:60.5')
       ALTER TABLE a MODIFY COLUMN s TIMESTAMP
       ALTER TABLE a MODIFY COLUMN s TEXT

   The build that wrote it read:

       SELECT s FROM a                            2016-12-31T23:59:60.500+00:00

3. unique_text_timestamp: two keys of a UNIQUE TEXT column that the build
   took as distinct times when the column became a TIMESTAMP.

       CREATE TABLE b (id INTEGER PRIMARY KEY, s TEXT UNIQUE)
       INSERT INTO b VALUES (1, '2016-12-31 23:59:60.5'), (2, '2017-01-01 00:00:00.5')
       ALTER TABLE b MODIFY COLUMN s TIMESTAMP

   The build that wrote it read:

       SELECT CAST(s AS TEXT) FROM b ORDER BY id  2016-12-31T23:59:60.500+00:00
                                                  2017-01-01T00:00:00.500+00:00

   Opened again by that build, whose recovery seals the rows, both read
   2017-01-01T00:00:00.500+00:00.

4. sealed_row_default, by generator_sealed.rs.txt placed at
   examples/sealed_default_fixture.rs and run as
   cargo run --example sealed_default_fixture -- <out>
   Row 1 is sealed before the column is added, so it reads the column from
   its default; the three changes are in the log alone.

       CREATE TABLE t (id INTEGER PRIMARY KEY)
       INSERT INTO t VALUES (1)
       PRAGMA CHECKPOINT
       ALTER TABLE t ADD COLUMN ts TIMESTAMP DEFAULT '2016-12-31 23:59:60.5'
       ALTER TABLE t MODIFY COLUMN ts TIMESTAMP NOT NULL
       ALTER TABLE t MODIFY COLUMN ts TEXT

   The build that wrote it read, then and after it opened the files again:

       SELECT ts FROM t                           2016-12-31T23:59:60.500+00:00
