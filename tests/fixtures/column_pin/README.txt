Databases whose tables hold a column rename with no version, as v0.4.0 and
v0.4.1 wrote them, read by tests/persistence/column_pin_test.rs. db.lock
files were left out. The expected answers in the test are what commit
2cee7aee read from each at its first open, recorded then.

Written by tag v0.4.0, each program placed under examples/ and run as

    cargo run --example <name> -- <out> <what>

generator_v0_4_0.rs.txt:
1. twice_int (what = twice_int): table u (id, a INTEGER DEFAULT 9,
   k TEXT DEFAULT 'dflt'), the row (1, 11, 'own'), a checkpoint, a renamed
   to b and k to l; table z with a rename and a drop and no row.
2. index (what = index): table i1 with B-tree indexes on an INTEGER and a
   TEXT column and an HNSW index on a vector column, each column then
   renamed; a column added with DEFAULT 5 and indexed; three rows.
3. h004, h006, h008 (what = random, seeds 4, 6 and 8): table u put through
   14 random renames, adds, drops, inserts and checkpoints. The statements
   are in h004.sql.txt, h006.sql.txt and h008.sql.txt.

generator_log_v0_4_0.rs.txt:
4. wal_rename (what = rename): a sealed row, x renamed to y, a checkpoint,
   then eight ADD COLUMN with a DEFAULT of another type than the column's,
   left in the log: the process ended without a close.

5. renamed_again: twice_int opened by commit 54efcb62, the last before
   column names were pinned, which renamed b to c and l to m, ran a
   checkpoint and closed. That commit reads c = 9 and m = 'dflt', the
   DEFAULTs, for row 1, and its checkpoint wrote the volume again in the
   current format.

generator_row_v0_4_0.rs.txt (tag v0.4.0, no arguments but the directory):
6. row_in_log: table u (id, a, x) with the row (1, 11, 22) in a volume, x
   renamed to y, a checkpoint, then the row (2, 12, 23) left in the log:
   the process ended without a close.

generator_more_v0_4_0.rs.txt (tag v0.4.0, the directory its only argument;
it writes no_column and the v0.4.0 state of vector under it):
7. no_column: table t (a INTEGER DEFAULT 7) with no primary key, the row
   (1) in a volume, a renamed to b and b to c. Commit 54efcb62 reads
   c = 7, the DEFAULT, so the volume holds a row and no column that is read.

generator_54efcb62.rs.txt (commit 54efcb62, run on a copy of a v0.4.0
database as `<dir> <what>`; its checkpoint writes the volumes in the
current format and leaves the renames without their order):
8. two_volumes (what = two_volumes, on twice_int): the row (2, 12, 'two')
   added and sealed into a second volume.
9. vector (what = vector, on the second database of
   generator_more_v0_4_0): table g (id, x, v VECTOR(2)) with two rows, x
   renamed to y by v0.4.0, then an HNSW index on v; table ok with (1, 10).

generator_nanos_v0_5_1.rs.txt (tag v0.5.1):
10. nanos_beside: table t (id, ts TIMESTAMP) with times held as
    nanoseconds, one of them after 2254, which the open reads to check;
    table ok with (1, 10). No column was renamed.

generator_typed_719a18a8.rs.txt (commit 719a18a8, from before a column
type change rewrote its volumes):
11. typed_beside: table t (id, k TEXT) with two rows sealed, then MODIFY
    COLUMN k TIMESTAMP, so the volume holds TEXT under a TIMESTAMP schema;
    table ok with (1, 10). No column was renamed.
