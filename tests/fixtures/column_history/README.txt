Databases written by older releases whose columns have a history the
current build must read back, read by
tests/persistence/older_column_history_test.rs. db.lock files were left out.

The generator was placed under examples/ at its tag and run as

    cargo run --example <name> -- <out>

1. renamed_by_v0_4_0 (generator_v0_4_0.rs.txt, tag v0.4.0): table t with a
   TIMESTAMP column a and an INTEGER column x, each with a DEFAULT, the row
   (1, '2024-01-01', 5), a checkpoint, a renamed to b and x to y; table u
   with INTEGER columns a and x and no DEFAULT, the row (1, 11, 22), a
   checkpoint, x renamed to y; table w with the same columns and row, a
   checkpoint, a renamed to "Tmp" and back to a, then x renamed to tmp; a
   checkpoint and a close. Each manifest carries its renames without a
   schema version, as written: w's holds Tmp twice and tmp once. The
   volumes hold the columns as a and x.
