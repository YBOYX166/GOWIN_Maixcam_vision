// Exercise the shipped report formatter without accessing a browser or device.
const fs=require('node:fs');
const assert=require('node:assert/strict');
const path=require('node:path');
const vm=require('node:vm');
const source=fs.readFileSync(path.resolve(__dirname,'../../../software/host_pc/geometry_v11/studio/studio.js'),'utf8');
const start=source.indexOf(' function comparisonLine(');
const end=source.indexOf(' function setupNote(',start);
assert(start>0&&end>start);
const label=vm.runInNewContext(source.slice(start,end)+'\ncomparisonLine',{fmt:(x,n)=>x.toFixed(n)});
const c={kind:'compared',method:'median',count:3,frames:[101,201,301],diagnostic_only:true,
         metric_authorized:false,accuracy_verified:false,links:3,mm:[300,121,170],
         volume_cm3:6171,view_shift_px:[1.09,2.17,.35],shift_px:.35};
const m={compareRequested:true,guided:true,repeat_only:true,feedback:true,accuracy_verified:false,
         frames:c.frames.slice(),turn_comparison:c,summary:{ok:true,show_model:true,median_mm:c.mm.slice()}};
const fresh=label(m);
assert.equal(fresh.mm,c.mm);
assert.match(fresh.note,/中位数已复核/);
assert(!label({...m,summary:{...m.summary,median_mm:[300,122,170]}}).mm);
assert(!label({...m,summary:{...m.summary,median_mm:null}}).mm);
assert.match(fresh.note,/2\.17 px/);
assert.equal(label({...m,compareRequested:false}),null);
for(const fields of [{links:2},{frames:[101,201,302]},{metric_authorized:true},
                     {method:'slope'},{shift_px:2.1},
                     {volume_cm3:61.71},{mm:[121,300,170]},{shift_px:-1},{shift_px:4.02},
                     {view_shift_px:[.8,5,2]},{view_shift_px:[1,NaN,2]},{method:'closed'},
                     {kind:'no_cycle'},{kind:'weak_depth'},{kind:'constructor'}]){
  assert(!label({...m,turn_comparison:{...c,...fields}}).mm);
}
assert(!label({...m,summary:{ok:true,show_model:false}}).mm);
assert(!label({...m,turn_comparison:null}).mm);
assert(!label({...m,feedback:false}).mm);
console.log('PASS third-view report and invalid or stale receipts');
