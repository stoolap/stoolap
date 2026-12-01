A database written by a build from before a TIMESTAMP held no leap second,
read by tests/persistence/leap_second_fixture_test.rs. The current build
cannot write it: it reads second 60 as the next minute.

Generator: commit ec0e44ba, program generator.rs.txt placed at
examples/leap_second_fixture.rs and run as

    cargo run --release --example leap_second_fixture -- <out>

The db.lock file was left out.

logged_leap: the process ended without closing, so every change is in the
log alone.

    CREATE TABLE a (id INTEGER PRIMARY KEY, ts TIMESTAMP)
    INSERT INTO a VALUES (1, '2016-12-31 23:59:60.5')
    ALTER TABLE a MODIFY COLUMN ts TEXT
    CREATE TABLE b (id INTEGER PRIMARY KEY, ts TIMESTAMP UNIQUE)
    INSERT INTO b VALUES (1, '2016-12-31 23:59:60.5'), (2, '2017-01-01 00:00:00.5')

The build that wrote it read, before it ended:

    SELECT ts FROM a                           2016-12-31T23:59:60.500+00:00
    SELECT CAST(ts AS TEXT) FROM b ORDER BY id 2016-12-31T23:59:60.500+00:00
                                               2017-01-01T00:00:00.500+00:00
