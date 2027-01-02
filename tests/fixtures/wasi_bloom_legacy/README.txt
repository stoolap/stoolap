This V5 database was created by the wasm32-wasip1 C API built from
v0.5.2 (5582367b86c24f30475b0ac6273db54f816896a3), before Bloom positions
were made independent of pointer width. Built with:

    cargo build --locked --target wasm32-wasip1 --no-default-features --features ffi --lib

Open an empty file database through that module, execute the following SQL,
then close it. Copy the wal/ and volumes/ directories (not db.lock).

    CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER);
    INSERT INTO t VALUES (1, 0);
    INSERT INTO t SELECT value + 1, 1 FROM generate_series(1, 9);
    PRAGMA CHECKPOINT;

The filter for v has 100 bits. Its legacy positions for zero are 36, 76 and
20; the 64-bit positions are 76, 16 and 56. The WASI smoke test copies the
fixture to a writable temp directory and queries v = 0, which must find id 1.
