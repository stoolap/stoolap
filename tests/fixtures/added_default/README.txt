Databases written by v0.4.0 with ADD COLUMN ... DEFAULT of another type
than the column's, for a row sealed before the add, read by
tests/persistence/added_default_fixture_test.rs. That release took the
default to the column's type when the statement ran, but logged only the
DEFAULT's text, and its replay read TRUE as a BOOLEAN whatever the column's
type. A checkpoint after that replay kept the BOOLEAN in the table's schema
record.

Generator: release v0.4.0 (commit 9134f441), program generator.rs.txt
placed at examples/upgrade_fixture.rs and run as

    cargo run --example upgrade_fixture -- <out>

added_backed_up comes from a later run of the program as it stands, whose
other outputs were not kept. db.lock files were left out. Each database holds table u (id, a, x) with
row (1, 11, 22) sealed by two checkpoints, then the steps below, the
process gone unclosed.

added_logged
    ALTER TABLE u ADD COLUMN s TEXT DEFAULT TRUE, in the log alone
added_checkpointed
    added_logged opened again by the same release and checkpointed: the
    log holds the schema with the replayed BOOLEAN as its default value,
    and the volume of row 1 is the one added_logged has
added_backed_up
    added_logged opened again by the same release, which took a backup
    with PRAGMA SNAPSHOT: the backup's schema holds the replayed BOOLEAN
added_all_logged
    s TEXT DEFAULT TRUE, i INTEGER DEFAULT '7', f FLOAT DEFAULT 3,
    b BOOLEAN DEFAULT 1, ts TIMESTAMP DEFAULT '2024-05-05',
    n TEXT DEFAULT 42 and j JSON DEFAULT '{"k": 1}' added, then
    INSERT INTO u (id, a, x) VALUES (2, 33, 44), in the log alone
renamed_added_logged
    ALTER TABLE u RENAME COLUMN a TO aa, then the add of added_logged, in
    the log alone
