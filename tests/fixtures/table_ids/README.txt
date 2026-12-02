A database written by a build from before table ids, read by
tests/persistence/table_identity_test.rs. The current build cannot write
it: every table it creates gets an id and a directory named by the id.

Generator: commit f2257625, program generator.rs.txt placed at
examples/table_ids_fixture.rs and run as

    cargo run --example table_ids_fixture -- <out>

db.lock files were left out.

1. sealed_before_ids: table s (id INTEGER PRIMARY KEY, n INTEGER), rows
   (1, 1) to (100, 100) sealed by a checkpoint, then closed. Its files are
   in volumes/s/, named after the table, and no log record carries an id.

Databases written by releases, read by
tests/persistence/table_id_move_test.rs. Generator: the release's tag,
program generator_releases.rs.txt placed at examples/table_ids_releases.rs
and run as

    cargo run --example table_ids_releases -- <out> <case>

Every one but the last holds table s (id INTEGER PRIMARY KEY, n INTEGER)
with rows (1, 1) to (100, 100). db.lock files were left out.

2. closed_by_v0_4_0, closed_by_v0_4_2, closed_by_v0_5_1: case a01 of that
   release. An index s_n on s (n), an empty table e (id INTEGER PRIMARY
   KEY, n INTEGER) with a unique index e_n on e (n), a view low of the
   rows of s with id <= 3, then closed. v0.4.0 leaves no directory for e;
   the other two leave one whose manifest lists no volume.
3. killed_after_a_commit: case a02_committed of v0.5.1. A checkpoint, then
   (101, 101), and the files copied while the database was open: the row
   is in the log alone.
4. only_an_empty_table_v0_4_0: case empty of v0.4.0. Table e alone, no
   row, then closed: no volumes/ directory at all.
5. catalog_copied_twice: case copied_twice of v0.5.1, the files copied
   with the program stopped by a debugger at src/storage/mvcc/engine.rs:6857
   in the second checkpoint: its copy of the catalog is written and its
   boundary is not published, so the log names s twice after the boundary.
