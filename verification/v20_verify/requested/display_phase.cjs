// Counterfactual only. Reuse actual ordered arrivals and drawing durations.
// Vary refresh phase and unknown clock offset instead of choosing a lucky one.
// No pictures, new source packets or generated receipts.
'use strict';
const assert=require('node:assert/strict');
const fs=require('node:fs');
const path=require('node:path');
const vm=require('node:vm');
const crypto=require('node:crypto');
const planFactory=vm.runInNewContext(fs.readFileSync(path.join(__dirname,
  '../../../software/host_pc/geometry_v11/v20/clocked/clock.js'),'utf8')+'\nclockPlan');
const trials={
  reference:'9897d86f070aa2345c76d56076d57019002aab7f0febe52e322f5031f5599583',
  '20261227_231142_440666':'ba8c7034312cca6dd9b798faddebe57e4d633ded7b55c7b250f30c49d6fca5dc'
};

function load(name) {
  const bytes=fs.readFileSync(path.join(__dirname,'../smooth/evidence',name,'trace.json'));
  assert.equal(crypto.createHash('sha256').update(bytes).digest('hex'),trials[name]);
  const {textures,browser}=JSON.parse(bytes);
  assert.equal(browser.length,2500);
  assert.equal(textures.length,browser.length);
  // An opened send precedes the read and host ACK follows the completed draw.
  // Assume a constant offset only for this sensitivity calculation.
  const lo=Math.max(...browser.map(f=>f.opened*1000-f.browser_read));
  const hi=Math.min(...browser.map(f=>f.ack*1000-f.browser_done));
  assert(lo<=hi);
  const plan=planFactory();
  let prev=0;
  const rows=browser.map((f,i)=>{
    const m=textures[i];
    assert(f.status==='draw' && f.seq===i+1 && m.seq===f.seq && f.complete===m.complete &&
           m.tick===f.tick && (!i||f.browser_read>=browser[i-1].browser_read));
    const done=1000*f.complete;
    const due=plan(done,BigInt(i?m.tick-textures[i-1].tick:1),i!==0);
    const v=m.selected?3:m.valid?1:0;
    const row={arrival:f.browser_read,duration:f.browser_done-f.browser_call,
               done,due,promotion:v>prev};
    prev=v;
    return row;
  });
  return {rows,lo,hi};
}

function run(rows, period, phase, offset, promote) {
  let prev=-Infinity, min=Infinity, gap=0, faster=0;
  const draws=new Float64Array(rows.length);
  for(let i=0;i<rows.length;i++){
    const f=rows[i];
    // At most two outstanding images. A later arrival makes the oldest
    // one eligible immediately, as in the page. No skipping or repeats.
    const next=rows[i+1]?.arrival??Infinity;
    const stop=promote && f.promotion;
    const earliest=stop?f.arrival:Math.max(f.arrival,Math.min(f.due-offset,next));
    const floor=Math.ceil((earliest-phase)/period);
    const frame=Math.max(prev+1,floor);
    const now=phase+frame*period;
    if(i+2<rows.length && rows[i+2].arrival<=now) return null;
    const t=now+f.duration;
    if(f.duration>period || t+offset-f.done>120 || now+offset-f.done < -1)return null;
    if(i)gap=Math.max(gap,t-draws[i-1]);
    draws[i]=t;
    if(f.promotion)faster+=t-f.arrival;
    prev=frame;
  }
  // Same half-open interior one-second count at each excluded end.
  for(let i=1,j=0;i<draws.length;i++){
    if(draws[i]-draws[0]<1000)continue;
    while(draws[j]<draws[i]-1000)++j;
    min=Math.min(min,i-j);
  }
  return {min,gap,wait:faster/rows.filter(r=>r.promotion).length};
}

for(const name of Object.keys(trials)){
  const {rows,lo,hi}=load(name);
  for(const hz of [60,120]){
    const pairs=[];
    const period=1000/hz;
    let failed=0;
    for(const offset of [lo,(lo+hi)/2,hi]){
      for(let i=0;i<12;i++) {
        const args=[rows,period,period*i/12,offset];
        const a=run(...args,false), b=run(...args,true);
        if(!a||!b){failed++;continue;}
        pairs.push([a,b]);
      }
    }
    const result=[0,1].map(k=>{
      const data=pairs.map(row=>row[k]);
      if(!data.length)return null;
      return {min:Math.min(...data.map(a=>a.min)),below40:data.filter(a=>a.min<40).length,
              maxGap:+Math.max(...data.map(a=>a.gap)).toFixed(2),
              meanPromotionWait:+(data.reduce((s,a)=>s+a.wait,0)/data.length).toFixed(2)};
    });
    console.log('SIMULATION',name,hz,'invalid',failed,'worseMinimum',
                pairs.filter(([a,b])=>a.min>b.min).length,JSON.stringify(result));
  }
}
