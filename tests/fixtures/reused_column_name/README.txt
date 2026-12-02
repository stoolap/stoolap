Databases written by builds from before an added column kept where it
began (commit 046ae693 and tag v0.4.2), read by
tests/cold_read/reused_column_name_test.rs. db.lock files were left out.
The test holds each to what the commit before the change, f639711c, reads
from it, by a scan and by the index: an upgrade changes no answer.

Generator: commit 046ae693, program generator.rs.txt placed at
examples/reused_name_fixtures.rs and run as

    cargo run --example reused_name_fixtures -- <out>

In each, table u holds (1, 11) and (2, 22) in one volume. Column a is then
renamed to p, p is dropped, and a column a is added with DEFAULT 9. Those
builds read 11 and 22 for the new column, the values of the dropped one,
where 9 is what the rows were given.

1. unique_index: CREATE UNIQUE INDEX u_a ON u(a), which that build accepts
   as it reads 11 and 22.
2. plain_index: CREATE INDEX u_a ON u(a).
3. unique_index_and_a_row_in_the_log (generator_row_in_the_log.rs.txt, the
   same commit): one sealed row (1, 11), the same three changes and the
   unique index, then (2, 9) inserted and a close with
   checkpoint_on_close=off, so the changes and row 2 are in the log alone,
   in records of that build.
4. unique_index_and_a_retyped_column (generator_v0_4_2.rs.txt, tag v0.4.2,
   which reads the added column the same way): rows (1, 11, 5) and
   (2, 22, 6), the same three changes and the unique index, then column z
   changed from INTEGER to TEXT, which v0.4.2 does without writing the
   volume again. The open rewrites that volume.
