Databases written by a build from before table ids, read by
tests/persistence/table_identity_test.rs. The current build cannot write
them: every table it creates gets an id and a directory named by the id.

Generator: commit f2257625, program generator.rs.txt placed at
examples/table_ids_fixture.rs and run as

    cargo run --example table_ids_fixture -- <out>

db.lock files were left out.

1. sealed_before_ids: table s (id INTEGER PRIMARY KEY, n INTEGER), rows
   (1, 1) to (100, 100) sealed by a checkpoint, then closed. Its files are
   in volumes/s/, named after the table, and no log record carries an id.

2. empty_beside_sealed: table s as above with an index s_n on n, written
   by the close's checkpoint instead; table e (id INTEGER PRIMARY KEY,
   n INTEGER) with a unique index e_n on n and no row; view low of the rows
   of s with n <= 3. Its files are in volumes/s/ and volumes/e/, the
   latter a manifest alone.

3. logged_beside_sealed: table s as in 1, sealed by a checkpoint, then
   table h (id INTEGER PRIMARY KEY, n INTEGER) with the row (1, 1), which
   the log alone holds; the files as they stood while the database was
   open, as a crash leaves them.

4. truncated_then_dropped: table s as in 1 and an empty table e, both
   covered by a checkpoint, then TRUNCATE TABLE e and DROP TABLE e, which
   the log alone holds; the files as they stood while the database was
   open. The drop removed volumes/e.

5. created_again_truncated_then_dropped: as 4, with the log holding
   DROP TABLE e, CREATE TABLE e, TRUNCATE TABLE e and DROP TABLE e, so the
   truncated table is one the log itself creates.
