// Unit checks for the optional timebase. No DOM, timers or video inputs.
const {readFileSync} = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');
const assert = require('node:assert/strict');
const src = readFileSync(path.join(__dirname,'../../../software/host_pc/geometry_v11/v20/clocked/clock.js'),'utf8');
const plan = vm.runInNewContext(src+'\nclockPlan()');
assert.equal(plan(1000,1n,false),1000);
assert.throws(()=>plan(Infinity,1n,true));
let previous=0, peak=0;
for (let i=0; i<700; i++) {
    // Real 27 MHz cadence, with a packet completion hiccup and loss.
    const gap=i%183===0;
    const arrival=1000+(i+1)*648686/27000+(i%97===4?12:Math.cos(i)*4);
    const due=plan(arrival,648686n,!gap);
    assert.ok(due>=arrival && due<=arrival+25 && due>previous);
    if (gap) assert.equal(due,arrival);
    peak=Math.max(peak,due-arrival);
    previous=due;
}
assert.equal(plan(50000,2700000n,true),50000);
assert.equal(plan(50024,648686n,false),50024);
assert.ok(peak>5 && peak<=25);
console.log('Clocked schedule: resets, finite timestamps, jitter, 700 bounds PASS');
