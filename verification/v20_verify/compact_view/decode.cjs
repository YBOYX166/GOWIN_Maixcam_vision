// Bounded one-at-a-time transfer from the local synthetic test. No sockets.
'use strict';
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const crypto = require('node:crypto');
const assert = require('node:assert/strict');
const code = fs.readFileSync(path.join(__dirname,
    '../../../software/host_pc/geometry_v11/v20/compact_view/unpack.js'), 'utf8');
const reader = vm.runInThisContext(code + '\nmakeTextureReader()');
const max = 1280*720*9/8 + 52;

function take(n) {
  const buffer = new Uint8Array(n);
  for (let i=0; i<n; ) {
    const got = fs.readSync(0, buffer, i, n-i, null);
    if (!got) throw Error('truncated pipe');
    i += got;
  }
  return buffer;
}
function sha(buffer) {
  return crypto.createHash('sha256').update(new Uint8Array(buffer)).digest('hex');
}
function corrupt(wire) {
  let b = wire.slice();
  b[8] ^= 1;
  assert.throws(() => reader(b.buffer, null), /画面校验/);
  assert.throws(() => reader(wire.slice(0, -1).buffer, null));
  b = wire.slice();
  b.fill(255, 4, 8);
  assert.throws(() => reader(b.buffer, null), /尺寸/);
  b = wire.slice();
  b.fill(0, 12, 15);
  assert.throws(() => reader(b.buffer, null), /回指/);
  b = wire.slice(0, 40);
  b.fill(255, 12);
  assert.throws(() => reader(b.buffer, null), /长度/);
}
let previous=null, expected=null, tested=false;
let older = null;
for (;;) {
  const n = new DataView(take(4).buffer).getUint32(0, true);
  if (n === 0) break;
  assert(n >= 12 && n <= max);
  const wire = take(n);
  const packed = wire[1] === 90;
  if (packed && !tested) { corrupt(wire); tested = true; }
  const t = performance.now();
  const output = reader(wire.buffer, previous);
  const elapsed = performance.now() - t;
  if (previous) assert.equal(sha(previous), expected);
  assert.notEqual(output, previous);
  expected = sha(output);
  if (packed && previous && older && output.byteLength === older.byteLength &&
      previous.byteLength === output.byteLength && previous.packed && older.packed)
    assert.equal(output, older);
  output.packed = packed;
  older = previous;
  previous = output;
  fs.writeSync(1, JSON.stringify([expected, elapsed, tested, process.memoryUsage().rss]) + '\n');
}
