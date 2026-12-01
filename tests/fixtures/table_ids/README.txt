Databases written by a build from before table ids, read by
tests/persistence/table_identity_test.rs. The current build cannot write
them: every table it creates gets an id and a directory named by the id,
and an open moves the directories of older tables to ids.

Generator: commit f2257625, program generator.rs.txt placed at
examples/table_ids_fixture.rs and run as

    cargo run --features test-failpoints --example table_ids_fixture -- <out>

db.lock files were left out. Every database is opened with
checkpoint_interval=3600, so no background checkpoint runs.

1. sealed_before_ids: table s (id INTEGER PRIMARY KEY, n INTEGER), rows
   (1, 1) to (100, 100) sealed by a checkpoint, then closed. Its files are
   in volumes/s/, named after the table, and no log record carries an id.

2. renamed_after_cut: tables a (rows 1 to 100), d (1 to 40) and b (1 to 50)
   sealed by a checkpoint. Then, in the log only: a renamed to c, a new
   table a with (1000, 1000), (101, 101) into c, b dropped and created
   again with (7, 7). The files as they stood then, a crash image: c's
   directory moved from volumes/a/ to volumes/c/ with its manifest still
   naming a, and d's in volumes/d/.

3. crashed_rename: table s (rows 1 to 100) sealed by a checkpoint, then the
   files as they stood when a rename of s to t had moved the directory to
   volumes/t/ and written no record: the log names s only.

4. dropped_left_behind: table t (rows 1 to 100) sealed by a checkpoint,
   then t dropped, a new t created with (5, 5), and a crash image taken.
   volumes/t/ was then put back as it was before the drop, as a drop whose
   file removal failed leaves it: the files of the dropped table, under the
   name the new table has.
