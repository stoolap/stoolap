Databases written by the build before a column added under a name another
column had stopped reading that column's values (commit 046ae693), read by
tests/cold_read/reused_column_name_test.rs. db.lock files were left out.

Generator: commit 046ae693, program generator.rs.txt placed at
examples/reused_name_fixtures.rs and run as

    cargo run --example reused_name_fixtures -- <out>

In each, table u holds (1, 11) and (2, 22) in one volume. Column a is then
renamed to p, p is dropped, and a column a is added with DEFAULT 9. That
build reads 11 and 22 for the new column.

1. unique_index: CREATE UNIQUE INDEX u_a ON u(a), which that build accepts
   as it reads 11 and 22. Read rightly both rows hold 9.
2. plain_index: CREATE INDEX u_a ON u(a).
