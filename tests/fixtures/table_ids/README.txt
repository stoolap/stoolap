Databases written by builds from before table ids, read by
tests/persistence/table_identity_test.rs. The current build cannot write
them: every table it creates gets an id and a directory named by the id,
and an open moves the directories of older tables to ids.

Generators: each program is placed at examples/table_ids_fixture.rs of a
checkout of its build and run as

    cargo run --features test-failpoints --example table_ids_fixture -- <out>

- generator.rs.txt, commit f2257625: fixtures 1 to 4, 6 to 8, 10 and 14.
- generator_v0_5_1.rs.txt, release v0.5.1: fixtures 5, 11, 13, 15, 19, 20
  and 28.
- generator_v0_4_2.rs.txt, release v0.4.2, without the feature and with an
  attempt number after <out>: fixture 9. Its writer thread races the
  checkpoint, so it was run until the log held a row of a copied table
  between two catalog copies; attempt 2 of a run did.
- generator_v0_3_7.rs.txt, release v0.3.7, without the feature: fixtures 12,
  16, 22, 23, 26, 27, 29, 30, 33, 35 to 40 and 42 to 45.
- generator_v0_4_2_counter.rs.txt, release v0.4.2, without the feature, on
  unix: fixture 17.
- generator_v0_4_0.rs.txt, release v0.4.0, without the feature: fixtures
  18, 21, 24, 25, 31, 32 and 41.
- generator_f9b770d9.rs.txt, commit f9b770d9, with the directory of
  fixture 11 before <out>: fixture 34.

db.lock files were left out. Every database of v0.4.0 and later is opened
with checkpoint_interval=3600, so no background checkpoint runs; v0.3.7 has
no checkpoint, and its generator writes no snapshot but the ones it asks
for.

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

5. published_before_manifests: table a, rows 1 to 100 sealed by a
   checkpoint, rows 101 to 150 inserted, and a crash image taken during a
   second checkpoint of v0.5.1, after it published its boundary and before
   it wrote any manifest: wal/checkpoint.meta is ahead of every manifest.

6. renamed_twice_crashed: table a, rows 1 to 100 sealed by a checkpoint,
   renamed to b, then the files as they stood when a rename of b to c had
   moved the directory to volumes/c/ and written no record. The manifest
   names a, the log b.

7. crashed_rename_to_a_dropped_name: table s, rows 1 to 100 sealed by a
   checkpoint, a table x created and dropped, then the files as they stood
   when a rename of s to x had moved the directory to volumes/x/ and
   written no record.

8. named_like_the_binding: tables "table_ids.bin" (rows 1 to 30) and
   "table_ids.tmp" (rows 1 to 20) sealed by a checkpoint, then closed.

9. copies_among_rows: tables t000 to t119, table t<n> holding rows 1 to
   n % 7 + 1, and a table w, sealed by a checkpoint; then a writer inserts
   into w while checkpoints run, and a crash image is taken after one that
   cut the log. Its catalog copies are written one by one after the cut, and
   an insert into w lies between two of them.

10. checkpoint_unpublished: table a, rows 1 to 100 sealed by a checkpoint,
    an empty table b created and rows 101 to 150 inserted into a, then a
    crash image taken during a second checkpoint after it wrote every
    manifest and before it published its boundary: a's manifest is ahead of
    wal/checkpoint.meta, and b has no directory.

11. uncut_then_published: table a, rows 1 to 100, then (1000, 1000) while a
    snapshot reader was open, so a checkpoint sealed rows 1 to 100 and wrote
    a's manifest without a boundary. A crash image taken during a second
    checkpoint of v0.5.1, after it published its boundary and before it
    wrote any manifest: the boundary lies past the rows of a's volumes.

12. snapshot_at_the_log_end: tables a (id INTEGER PRIMARY KEY, n INTEGER,
    rows 1 to 100) and b (rows 1 to 50), no other index, then a snapshot of
    v0.3.7 and a close. The snapshot's LSN is the log's last record and the
    published checkpoint, so a migration's cut takes that boundary again.

13. straddled_then_unbounded: table a, rows 1 to 100 and then 101 to 150,
    each sealed by a checkpoint of v0.5.1 that cut the log; table b created
    after, rows 1 to 50, then (1000, 1000) while a snapshot reader was open,
    so a checkpoint sealed rows 1 to 50 and wrote b's manifest without a
    boundary; a crash image taken then. The oldest log file starts with rows
    of a and holds a's catalog copy after them, past the first cut.

14. rotated_after_cut: table a, rows 1 to 100 sealed by a checkpoint, then
    with wal_max_size=2048 a table c created with rows 1 to 50 and 51 to 100
    and rows 101 to 150 into a, and a crash image taken. The log rotated
    between them: c is created in the oldest file and gets rows in the next.

15. dropped_then_unbounded: table a, rows 1 to 100 and then 101 to 150,
    each sealed by a checkpoint of v0.5.1 that cut the log, then a dropped,
    table b created with rows 1 to 50, and (1000, 1000) while a snapshot
    reader was open, so a checkpoint sealed rows 1 to 50 and wrote b's
    manifest without a boundary. A crash image taken during the next
    checkpoint, after it published its boundary and before it wrote any
    manifest: no manifest holds a boundary below b's rows.

16. last_table_dropped: table a (rows 1 to 100), a snapshot of v0.3.7, then
    a dropped and the database closed: the log drops the snapshot's only
    table.

17. counter_before_unbounded: table c (id INTEGER PRIMARY KEY AUTO_INCREMENT,
    n INTEGER) given a row with the generated id 1 that is then deleted;
    table a (rows 1 to 100) and table d; (1000, 1000) into d while a
    snapshot reader was open, so a checkpoint sealed a's rows and wrote a's
    manifest without a boundary. The next checkpoint of v0.4.2 published
    its boundary, and a's manifest could not be written (its directory was
    made read-only for it), as a crash after the publication leaves it.
    v0.4.2's catalog copies carry no id counter: only c's insert in the
    log says 1 was given.

18. view_before_unbounded: a view v (SELECT 1 AS id) created before any
    table, then table a (rows 1 to 100) and table d; (1000, 1000) into d
    while a snapshot reader was open, so a checkpoint of v0.4.0 sealed a's
    rows and wrote a's manifest without a boundary. The files as they stood
    then, with the checkpoint.meta of the next checkpoint planted into
    them: v0.4.0 publishes its boundary before it writes its catalog copies,
    and a crash between leaves the view in its creating record alone.

19. recreated_then_unbounded: as fixture 15, but the table created after
    the drop takes the dropped table's name a: rows 1 to 50 sealed without
    a boundary, (1000, 1000) left in the log, and the dropped a's rows
    begin the oldest log file.

20. rolled_back_create_then_unbounded: table a, rows 1 to 100, then a
    transaction that created table x (id INTEGER PRIMARY KEY, u INTEGER
    UNIQUE) and rolled back, which logs the index of u and a drop of x
    while x's creating record never commits; then (1000, 1000) into a while
    a snapshot reader was open, and the crash image of fixture 11.

21. created_before_an_uncopied_boundary: table a as in fixture 18, sealed
    without a boundary, then dropped, and an empty table b created. The
    files as they stood then, with the checkpoint.meta of the next
    checkpoint of v0.4.0 planted into them: its boundary lies past b's
    creating record, and no catalog copy follows it.

22. first_snapshot_uncommitted: a view v, table a (rows 1 to 100) renamed
    to c, an index c_n on c (n), table b (rows 1 to 50), then a first
    snapshot of v0.3.7. Planted as a crash leaves it once every table file
    is in place: the log cut back to the snapshot's LSN, which
    checkpoint.meta holds, and snapshot_meta.bin removed. No record after
    the snapshot's LSN creates the view or the index.

23. log_cut_then_last_table_dropped: table a given ten rows before each of
    four snapshots of v0.3.7, which cut the log past its creating record,
    then (1000, 1000) and a dropped. The log starts with rows of a.

24. manifests_cut_short: tables a (rows 1 to 100) and b (rows 1 to 50),
    never checkpointed, then the first checkpoint of v0.4.0. Planted as a
    crash between its two manifest writes leaves it: the files as they
    stood before it, with what it wrote but volumes/b/manifest.bin. Its
    log file, which follows its boundary and holds the catalog copies,
    stands beside the one before it, which holds the rows: v0.4.0 has them
    in one file until it truncates.

25. index_copy_cut_short: an empty table b with a unique index b_n on
    b (n), never checkpointed, then a checkpoint of v0.4.0. Planted as a
    crash after the catalog copy of the table and before that of its index
    leaves it: the files before the checkpoint, its checkpoint.meta, and
    the first two records of its log file, the copy of b and its commit.

26. recordless_table_beside_a_logged_one: a first snapshot cut short as in
    fixture 22, of table a (rows 1 to 100, an index a_n on a (n)), created
    in a transaction, for which v0.3.7 logs no record, and table b (rows 1
    to 50), created outside one.

27. recordless_table_after_a_dropped_one: a first snapshot cut short as in
    fixture 22, of a table t created in a transaction, holding (7, 70),
    after a table t (rows 1 to 10) that the log created and dropped.

28. retyped_then_dropped_beside_unbounded: table t, then table a (rows 1 to
    100), t's column n changed to FLOAT and t dropped, then (1000, 1000)
    into a while a snapshot reader was open, and the crash image of
    fixture 11.

29. recreated_in_a_transaction: a first snapshot cut short as in fixture
    22, of a table t holding (1, 10) that a transaction dropped and
    created again, empty; v0.3.7 logs no record for either.

30. dropped_after_an_unrecorded_snapshot: table t (rows 1 to 10) and table
    k (rows 1 to 3), a first snapshot of v0.3.7, then DROP TABLE t, which
    leaves the snapshot file of t. Planted as v0.3.7 leaves it when it
    could not write snapshot_meta.bin, which it does not report:
    snapshot_meta.bin removed, the log whole.

31. index_copy_cut_short_after_a_column: fixture 25 with a column added to
    b after the index was created.

32. index_copy_cut_short_after_a_rotation: fixture 25 with rows 1 to 200 in
    b, written with wal_max_size=4096, so that v0.4.0 rotated the log into
    files named wal_ before the checkpoint.

33. renamed_then_its_name_taken: a first snapshot cut short as in fixture
    22, of table a holding (1, 1) renamed to b, a new table a holding
    (5, 5), and then (9, 9) into b.

34. id_beside_unbounded: fixture 11 opened by a build that gives a new
    table an id and leaves the tables from before ids as they are, then
    table z holding (1, 1), which took an id, and a crash image. No
    table_ids.bin exists.

35. row_at_the_snapshot_lsn: table t holding (1, 1), a first snapshot of
    v0.3.7, then (2, 2). Planted as a snapshot taken while the transaction
    of (2, 2) was committing leaves it, v0.3.7 logging a row before it
    applies it: snapshot_meta.bin removed, and the LSN in checkpoint.meta
    and in the snapshot file's header moved to the record of that row,
    the checksum that ends each written again.

36. renamed_at_the_snapshot_lsn: table a holding (1, 1), renamed to b,
    then a first snapshot of v0.3.7. Planted as a snapshot taken between
    the rename's record and its commit leaves it, v0.3.7 renaming before
    it logs: as fixture 35, the LSN moved back to the rename's record.

37. rows_after_an_unrecorded_snapshot: tables a and b, each holding
    (1, 1), a first snapshot of v0.3.7, then (2, 2) into b and into a.
    Planted as fixture 30: snapshot_meta.bin removed, the log whole.

38. retyped_without_a_creating_record: table a holding (1, 1), a first
    snapshot of v0.3.7, then a table b created in a transaction, for which
    v0.3.7 logs no record, and ALTER TABLE b MODIFY COLUMN n FLOAT, which
    it logs. Planted as fixture 30: snapshot_meta.bin removed, the log
    whole.

39. dropped_unlogged_then_created: table t holding (1, 1), a snapshot of
    v0.3.7, then DROP TABLE t in a transaction, for which v0.3.7 logs no
    record, CREATE TABLE t outside one and (2, 2) into it. v0.3.7 reopens
    it with (2, 2) alone.

40. parent_created_as_a_snapshot_began: table x, table p holding (1, 1),
    and a table c a transaction created with a foreign key to p, for which
    v0.3.7 logs no record, then a first snapshot. Planted as a snapshot
    that took its LSN before p was created leaves it, v0.3.7 taking the
    LSN before it lists the tables: as fixture 35, the LSN moved back to
    the commit of x's creating record. v0.3.7 reopens it with (1, 1) in p
    and the foreign key in force.

41. backup_read_as_snapshots: table t holding (1, 1) and (2, 2), PRAGMA
    SNAPSHOT of v0.4.0 and a close, whose checkpoint wrote a catalog copy
    of t after the backup. Then volumes/ was removed, and the backup's
    ddl-*.bin and manifest-*.json files, so that an open reads the backup
    as the snapshots of a database from before volumes. Its snapshot file
    carries no LSN, as no backup of v0.4.0 or later does.

42. dropped_unlogged_then_created_in_the_log: fixture 39 without the
    snapshot, so the log alone. v0.3.7 reopens it with (2, 2) alone.

43. dropped_unlogged_then_created_after_a_snapshot_at_0: a table t a
    transaction created, a snapshot of v0.3.7 before the transaction
    committed and before any record was logged, so at LSN 0, then the
    commit, (1, 1) and the statements of fixture 39 after its snapshot.
    v0.3.7 reopens it with (2, 2) alone.

44. dropped_unlogged_then_created_after_an_empty_snapshot: fixture 42
    after a snapshot of v0.3.7 taken while the database held no table,
    which leaves a checkpoint.meta and a snapshot_meta.bin at LSN 0 and no
    table's snapshot. v0.3.7 reopens it with (2, 2) alone.

45. dropped_unlogged_then_created_before_a_snapshot_cut_short: fixture 42
    with the first snapshot of v0.3.7 cut short before the file of t took
    its name: checkpoint.meta holds the snapshot's LSN, 9, snapshots/t holds
    a .bin.tmp alone and no snapshot_meta.bin exists. v0.3.7 reopens it
    with (2, 2) alone.

The test of fixtures 12, 22, 26, 27, 29, 30, 33 and 35 to 38 expects what
v0.3.7 itself answered after reopening each of them, snapshot_meta.bin
removed, and fixtures 12, 22 and 37 also with the snapshot file of b
renamed to .bin.tmp.
