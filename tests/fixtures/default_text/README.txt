Databases whose tables keep a column's DEFAULT as text without its value,
read by tests/persistence/default_text_fixture_test.rs. db.lock files were
left out.

Program generator.rs.txt, placed at examples/default_text.rs in a checkout
of the tag and run as

    cargo run --example default_text -- <out> <mode>

Each database holds table t: row 1 written and checkpointed (in v0.3.5
a snapshot), row 2 written after, then six columns added:

    a INTEGER   DEFAULT 2 + 3
    b TIMESTAMP DEFAULT CAST('2200-01-01' AS TIMESTAMP)
    c TEXT      DEFAULT UPPER('a')
    d FLOAT     DEFAULT 10 / 4
    e INTEGER   DEFAULT 7
    f TIMESTAMP DEFAULT NOW()

In the session that added them, both rows read 5, 2200-01-01, 'A', 2.0, 7
and the time of the add. After a reopen by the same release they read NULL
in a to d and f, and 7 in e.

v0_3_5_snapshot   tag v0.3.5, mode snapshot: a snapshot after the adds,
                  then a close. Its snapshots keep the DEFAULT as text.
v0_3_7_logged     tag v0.3.7, mode logged: the adds in the log alone, the
                  process gone without a close.
v0_3_7_closed     tag v0.3.7, mode closed: a close after the adds.
v0_4_2_logged     tag v0.4.2, mode logged.
v0_4_2_reopened   v0_4_2_logged opened by v0.4.2 (mode read) and closed:
                  that close wrote both rows into a volume with NULL in
                  a to d and f.
