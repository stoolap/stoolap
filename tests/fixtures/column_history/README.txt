Databases written by older releases whose columns have a history the
current build must read back, read by
tests/persistence/older_column_history_test.rs. db.lock files were left out.

Each generator was placed under examples/ at its tag and run as

    cargo run --example <name> -- <out> [snapshot]

1. renamed_by_v0_4_0 (generator_v0_4_0.rs.txt, tag v0.4.0): table t with a
   TIMESTAMP column a and an INTEGER column x, each with a DEFAULT, the row
   (1, '2024-01-01', 5), a checkpoint, a renamed to b and x to y, a
   checkpoint and a close. The manifest carries the two renames without a
   schema version, and the volume holds the columns as a and x.
2. defaults_of_v0_3_5_in_the_log (generator_v0_3_5.rs.txt, tag v0.3.5):
   table t holding row 1, then three columns added with a DEFAULT: m with
   7, k with 2 + 3 and c with CAST('2200-01-01' AS TIMESTAMP), then row 2.
   v0.3.5 keeps the text of a DEFAULT and not its value. In the session
   that added the columns it reads 7, 5 and 2200-01-01 for row 1; after a
   reopen it reads NULL for all three.
3. defaults_of_v0_3_5_in_a_snapshot: the same, with a snapshot before the
   close.
