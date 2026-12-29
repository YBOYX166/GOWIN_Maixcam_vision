'use strict';
// Only the synthetic exercise in frames.py is admissible here. No image reader,
// external URLs, or automatic lookup of a current camera or most recent dump.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {createHash} = require('node:crypto');
const directory = path.resolve(__dirname, '../../../.sim_out/v20/live_relief');
const names = ['none','live_points','visible_surface','single','joint'];
const reference = {
  live: 'f50e012277ff73e821b2ad7fb7e338c4497816846c743683b659e0fad5bbd31e',
  history: 'd845eabaca32a0f1b41b67ca7ffcc52f107a5367b44bfbd8743c9a559d753f99'
};

function audit(data) {
  assert.equal(data.analytic_only,true);
  for (const k of ['device','authority','display']) assert.equal(data[k],false,k);
  for (const [k,v] of Object.entries(reference)) assert.equal(data[k],v,k);
  assert.deepEqual(data.missing,[539,557]);
  assert.equal(data.rows.length,1178);
  let next=1, time=-1, epoch=1;
  const counts=Object.fromEntries(names.map(k=>[k,0]));
  for (const row of data.rows) {
    assert.equal(row.length,5);
    const [s,t,e,k,b]=row;
    if(data.missing.includes(next)) ++next;
    assert.equal(s,next++);
    assert.ok(Number.isFinite(t) && t>time && (s!==1 || t===0));
    assert.ok(Number.isSafeInteger(e) && (e===epoch || e===epoch+1));
    assert.ok(Number.isSafeInteger(k) && k>=0 && k<names.length);
    assert.ok(typeof b==='string' && b.length<=8*4096 && b.length%8===0);
    assert.equal(Buffer.from(b,'base64').toString('base64'),b);
    if(k===0) assert.equal(b,'');
    else if(k>2) assert.equal(b.length,64);
    else assert.ok(b.length>0);
    if([540,558].includes(s)||s<19||s>=1167) assert.equal(k,0);
    ++counts[names[k]]; time=t; epoch=e;
  }
  for (const k of names) assert.equal(counts[k],data.counts[k]??0,k);
  let pos=558;
  for (const k of [1,2,4]) {
    const row=data.rows.find(a=>a[0]>pos&&a[3]===k);
    assert.ok(row,'missing recovery stage '+k);
    pos=row[0];
  }
}
function load(number, pin) {
  assert.match(number,/^\d\d$/);
  assert.match(pin,/^[0-9a-f]{64}$/);
  const file=path.join(directory,'arrival'+number+'.json');
  assert.ok(fs.statSync(file).size<8*1024*1024);
  const body=fs.readFileSync(file);
  assert.equal(createHash('sha256').update(body).digest('hex'),pin,'trace changed');
  const data=JSON.parse(body);
  audit(data);
  return data;
}
function fragment(data,sampled) {
  audit(data);
  const rows=sampled?data.rows.filter(([s,,,k],i,a)=>
    s%5===0||(s>=532&&s<=566)||!i||i===a.length-1||
    a[i-1][3]!==k||a[i+1][3]!==k||a[i-1][2]!==a[i][2]):data.rows;
  const safe=JSON.stringify({sampled,missing:data.missing,rows}).replaceAll('<','\\u003c');
  const page=fs.readFileSync(path.join(__dirname,'inspect.html'),'utf8');
  assert.equal(page.split('__PG20_EVENTS__').length,2);
  const result=page.replace('__PG20_EVENTS__',()=>safe);
  if(sampled) assert.ok(Buffer.byteLength(result)<1000000);
  return result;
}
function write(data,number) {
  assert.match(number,/^\d\d$/);
  const shell=fs.readFileSync(path.join(__dirname,'shell.html'),'utf8');
  assert.equal(shell.split('__PG20_INSPECT__').length,2);
  const file=path.join(directory,'pg200-recovery-'+number+'.html');
  fs.writeFileSync(file,shell.replace('__PG20_INSPECT__',()=>fragment(data,false)),{flag:'wx'});
  return file;
}
module.exports={load,fragment,audit,write};
if(require.main===module) {
  const [n,pin]=process.argv.slice(2);
  console.log(write(load(n,pin),n));
}
