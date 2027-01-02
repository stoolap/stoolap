// Copyright 2025 Stoolap Contributors
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Opens a file database through the wasm32-wasip1 C API, runs ANALYZE (which
// gives the database a secondary index, so closing it builds a side file),
// closes it and opens it again. Then scans sealed rows beside hidden ids far
// from theirs. A Rust panic surfaces as a wasm trap, which fails the run.
// Also reads native and legacy WASI volumes, and reopens a new WASI volume natively.
// Usage: node wasi-reopen.cjs <stoolap.wasm> <native stoolap>

const assert = require("node:assert/strict");
const { execFileSync } = require("node:child_process");
const fs = require("fs");
const os = require("os");
const path = require("path");
const { WASI } = require("node:wasi");

const hostDir = fs.mkdtempSync(path.join(os.tmpdir(), "stoolap-wasi-"));
const wasi = new WASI({ version: "preview1", preopens: { "/data": hostDir } });
const wasm = new WebAssembly.Module(fs.readFileSync(process.argv[2]));
const instance = new WebAssembly.Instance(wasm, wasi.getImportObject());
wasi.initialize(instance);
const api = instance.exports;

function cstr(s) {
  const bytes = Buffer.from(s + "\0");
  const ptr = api.__wbindgen_malloc(bytes.length, 1);
  new Uint8Array(api.memory.buffer).set(bytes, ptr);
  return ptr;
}

function readCstr(ptr) {
  const mem = new Uint8Array(api.memory.buffer);
  let end = ptr;
  while (mem[end]) end++;
  return Buffer.from(mem.subarray(ptr, end)).toString();
}

function call(what, f) {
  let rc;
  try {
    rc = f();
  } catch (e) {
    console.error(`TRAP  ${what}\n      ${e}`);
    process.exit(1);
  }
  console.log(`${rc === 0 ? "ok  " : "FAIL"}  ${what}`);
  return rc;
}

function close(db) {
  if (call("close", () => api.stoolap_close(db)) !== 0) process.exit(1);
}

// Every side index file under the database directory
function sideFiles(dir) {
  return fs
    .readdirSync(dir, { recursive: true })
    .filter((name) => name.endsWith(".sidx"));
}

function assertBloomSection(writer, expectedKind) {
  const dir = path.join(hostDir, writer);
  const volumes = fs.readdirSync(dir, { recursive: true }).filter((name) => name.endsWith(".vol"));
  assert(volumes.length > 0, `${writer} writer did not seal a volume`);
  for (const volume of volumes) {
    const bytes = fs.readFileSync(path.join(dir, volume));
    assert.equal(bytes.toString("ascii", bytes.length - 4), "STV5", volume);
    // The V5 footer names the section table: count, entry size, then entries.
    const table = Number(bytes.readBigUInt64LE(bytes.length - 32));
    const count = bytes.readUInt32LE(table);
    const size = bytes.readUInt32LE(table + 4);
    const blooms = [];
    for (let i = 0; i < count; i++) {
      const entry = table + 8 + i * size;
      const kind = bytes.readUInt32LE(entry);
      if (kind === 9 || kind === 12) blooms.push([kind, bytes.readUInt32LE(entry + 4)]);
    }
    assert.deepEqual(blooms, [[expectedKind, 0]], `${writer}: expected only optional Bloom section ${expectedKind}`);
  }
}

const out = api.__wbindgen_malloc(8, 8);

function open(name = "db") {
  if (call("open", () => api.stoolap_open(cstr(`file:///data/${name}`), out)) !== 0) {
    console.error(`      ${readCstr(api.stoolap_errmsg(0))}`);
    process.exit(1);
  }
  return new DataView(api.memory.buffer).getUint32(out, true);
}

function exec(db, sql) {
  if (call(sql, () => api.stoolap_exec(db, cstr(sql), out)) !== 0) {
    console.error(`      ${readCstr(api.stoolap_errmsg(db))}`);
    process.exit(1);
  }
  return new DataView(api.memory.buffer).getBigInt64(out, true);
}

function queryIntegers(db, sql) {
  assert.equal(call(sql, () => api.stoolap_query(db, cstr(sql), out)), 0);
  const rows = new DataView(api.memory.buffer).getUint32(out, true);
  try {
    const names = Array.from({ length: api.stoolap_rows_column_count(rows) },
      (_, i) => readCstr(api.stoolap_rows_column_name(rows, i)));
    const result = [];
    let rc;
    while ((rc = api.stoolap_rows_next(rows)) === 100) {
      result.push(Object.fromEntries(names.map((name, i) => [name, api.stoolap_rows_column_int64(rows, i)])));
    }
    assert.equal(rc, 101, sql);
    return result;
  } finally {
    api.stoolap_rows_close(rows);
  }
}

function nativeQuery(name, sql) {
  const output = execFileSync(process.argv[3], [
    "--agent", "-d", `file://${path.join(hostDir, name)}`, "-e", sql,
  ], { encoding: "utf8" });
  return output.trim().split("\n").map((line) => JSON.parse(line)).find((row) => row.stmt === 1).rows;
}

let db = open();
exec(db, "CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER)");
exec(db, "INSERT INTO t VALUES (1, 1)");
exec(db, "ANALYZE t");
close(db);

// A build that fails with an I/O error is given up without a panic, so
// the side file is what shows the build ran
if (sideFiles(hostDir).length === 0) {
  console.error("closing the database wrote no side index file");
  process.exit(1);
}

db = open();
const affected = exec(db, "UPDATE t SET v = 2 WHERE id = 1");

// Each far id below is 2^32 away from one of the rows 1500 to 1502, which a
// 32-bit offset would take it for. Closing the database seals its rows
exec(db, "CREATE TABLE s (id INTEGER PRIMARY KEY, v INTEGER)");
exec(db, "CREATE TABLE copied (id INTEGER PRIMARY KEY, v INTEGER)");
exec(db, "INSERT INTO s SELECT value, value FROM generate_series(0, 9999)");
close(db);
db = open();
exec(db, "INSERT INTO s VALUES (4294968796, 20000)");
close(db);
db = open();
exec(db, "DELETE FROM s WHERE id = 4294968796");
exec(db, "INSERT INTO s VALUES (4294968797, 1), (-4294965794, 1)");
const copied = exec(db, "INSERT INTO copied SELECT id, v FROM s WHERE v < 10000");
close(db);

if (affected !== 1n) {
  console.error(`the reopened database updated ${affected} rows, 1 expected`);
  process.exit(1);
}
if (copied !== 10002n) {
  console.error(`the scan of sealed and new rows gave ${copied} rows, 10002 expected`);
  process.exit(1);
}

try {
  const nativeDir = path.join(hostDir, "native");
  nativeQuery("native", `CREATE TABLE t (id INTEGER PRIMARY KEY, k INTEGER, v INTEGER);
     CREATE INDEX t_k ON t(k);
     INSERT INTO t SELECT value + 1, ((value * 37) % 100) * 15, ((value * 37) % 100) * 15
         FROM generate_series(0, 99);
     PRAGMA CHECKPOINT;`);
  assert(sideFiles(nativeDir).length > 0, "the native CLI did not seal the indexed table");
  assertBloomSection("native", 9);

  db = open("native");
  const stats = "PRAGMA INDEX_READ_STATS";
  const [before] = queryIntegers(db, stats);
  assert.deepEqual(queryIntegers(db, "SELECT id FROM t WHERE k = 0"), [{ id: 1n }]);
  const [after] = queryIntegers(db, stats);
  assert(after.probes > before.probes, "indexed equality must probe the side file");
  assert(after.candidates > before.candidates, "the side file must yield a candidate");
  const scan = "SELECT id FROM t WHERE v = 0";
  assert.deepEqual(queryIntegers(db, scan), [{ id: 1n }]);
  close(db);

  fs.cpSync(path.join(__dirname, "../../tests/fixtures/wasi_bloom_legacy"),
    path.join(hostDir, "legacy"), { recursive: true });
  db = open("legacy");
  assert.deepEqual(queryIntegers(db, scan), [{ id: 1n }], "legacy WASI Bloom positions");
  close(db);

  db = open("wasi");
  exec(db, "CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER)");
  exec(db, "INSERT INTO t VALUES (1, 0)");
  exec(db, "INSERT INTO t SELECT value + 1, 1 FROM generate_series(1, 9)");
  exec(db, "PRAGMA CHECKPOINT");
  close(db);
  assertBloomSection("wasi", 12);
  assert.deepEqual(nativeQuery("wasi", scan), [[1]], "native read of a WASI volume");
} finally {
  fs.rmSync(hostDir, { recursive: true, force: true });
}
