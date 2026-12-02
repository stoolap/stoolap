Databases written by release v0.3.7, from before volumes, read by
tests/persistence/v037_reading_test.rs. Fixtures 1 to 4 are each a first
snapshot whose snapshots/snapshot_meta.bin was never written, as a crash
during the snapshot leaves it. db.lock files were left out.

Generator: tag v0.3.7, program generator.rs.txt placed at
examples/v037_fixtures.rs and run as

    cargo run --example v037_fixtures -- <out>

It writes more databases than are kept here. The answers the tests hold are
the rows the v0.3.7 binary gave on reopening each one.

1. row_at_the_snapshot_lsn: table t holding (1, 1), a first snapshot, then
   (2, 2). Edited by the generator into what a snapshot taken while the
   transaction of (2, 2) was committing leaves, v0.3.7 logging a row before
   it applies it: the LSN in checkpoint.meta and in the snapshot file's
   header moved to the record of that row, each checksum written again.
   v0.3.7 reads (1, 1) and (2, 2).
2. renamed_at_the_snapshot_lsn: table a holding (1, 1), renamed to b, then
   a first snapshot. Edited as fixture 1 into what a snapshot taken between
   the rename's record and its commit leaves, v0.3.7 renaming before it
   logs: the LSN moved back to the rename's record. v0.3.7 reads b with
   (1, 1) and no a.
3. rows_after_an_unrecorded_snapshot: tables a and b, each holding (1, 1), a
   first snapshot, then (2, 2) into b and into a. v0.3.7 reads both rows
   in each; with the snapshot file of b still named .bin.tmp, as a crash
   before its rename leaves it, v0.3.7 reads a whole and no b.
4. retyped_without_a_creating_record: table a holding (1, 1), a first
   snapshot, then a table b created in a transaction, for which v0.3.7 logs
   no record, and ALTER TABLE b MODIFY COLUMN n FLOAT, which it logs.
   v0.3.7 reads a with (1, 1) and no b.

generator_large_snapshot.rs.txt, at the same tag, writes a database whose
table big has a snapshot file above 16 MiB (43 MB of files, not kept here):
a column with a default added before the snapshot and one row updated
after it. v0.3.7 reads n = -1 and c = 7 for the row. The default is also
held by a test in migration_v037_test.rs that writes such a snapshot
itself; the updated row is not, as it needs the log v0.3.7 writes.

Fixtures 5 to 9 come from generator_recreated.rs.txt, at the same tag. In
each, table t holding (1, 1) is dropped inside a transaction, for which
v0.3.7 logs no record, created again outside one and given (2, 2). v0.3.7
reopens each with (2, 2) alone. The test holds each to both rows, not to
that answer: a creating record of v0.3.7 is the same bytes as a catalog
copy of v0.4.0 or v0.4.1, whose table keeps its rows (fixture 10).

5. recreated_after_a_snapshot: a snapshot of v0.3.7 before the drop. The
   log holds two CreateTable records of t and no DropTable.
6. recreated_after_a_snapshot_at_0: t created in a transaction, a snapshot
   before the transaction committed and before any record was logged, so
   at LSN 0, then the commit, (1, 1) and the drop. The log holds one
   CreateTable record of t, the second table's: the first came with the
   snapshot.
7. recreated_before_a_snapshot_cut_short: every statement, then a first
   snapshot cut short before the file of t took its name: checkpoint.meta
   holds the snapshot's LSN, snapshots/t holds a .bin.tmp alone and no
   snapshot_meta.bin exists.
8. recreated_in_the_log: no snapshot, so the log alone.
9. recreated_after_an_empty_snapshot: a snapshot taken while the database
   held no table, which leaves a snapshot_meta.bin at LSN 0 and no table's
   snapshot.

10. copy_after_a_stopped_restore: a table named "ddl.bin" holding (1, 1)
    and a snapshot, written by v0.3.7 (generator_copy_v0_3_7.rs.txt). Then
    opened and closed by v0.4.0 (generator_copy_v0_4_0.rs.txt), which takes
    the directory snapshots/ddl.bin for a backup's file, keeps the snapshot
    and writes a catalog copy of the table after its checkpoint. Then
    PRAGMA RESTORE of v0.4.0, stopped in gdb at engine.rs:4754, after the
    table directories under volumes/ were removed and before the log was
    reset. The image is the copy taken there, without the empty volumes/
    directory, which the test makes. Nothing dropped the table: it holds
    (1, 1).
