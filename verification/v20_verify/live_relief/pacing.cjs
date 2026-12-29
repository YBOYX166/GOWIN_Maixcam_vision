'use strict';
const assert=require('node:assert/strict');
const {load}=require('./inspect.cjs');

// Mirrors motion_rig.STEP (mode 2 of calibration.observations.PERIODS).
const step=648686.4406779661/27000;
function minimum(points,d){
  assert.ok(points.length>1 && d>0);
  const n=points.length,last=points[n-1][1];
  for(let i=1;i<n;i++) assert.ok(points[i][1]>points[i-1][1]);
  if(last-points[0][1]<d)return null;
  // [x, x+d) at the left and right edges, and (x, x+d] after every
  // interior event. Using two pointers counts new callbacks, never refreshes.
  let right=0;
  while(right<n&&points[right][1]<points[0][1]+d)right++;
  const result={count:right,first:points[0][0],last:points[right-1][0]};
  function record(left,stop){
    if(stop-left<result.count)Object.assign(result,{
      count:stop-left,first:left===stop?null:points[left][0],last:left===stop?null:points[stop-1][0]});
  }
  for(let i=0;i<n&&points[i][1]<last-d;i++){
    while(right<n&&points[right][1]<=points[i][1]+d)right++;
    record(i+1,right);
  }
  record(points.findIndex(row=>row[1]>=last-d),n-1);
  return result;
}
function statistics(data) {
  const nominal=Array.from({length:data.rows.at(-1)[0]},(_,i)=>[i+1,i*step]);
  const incoming=nominal.filter(([s])=>!data.missing.includes(s));
  const host=data.rows;
  const groups={nominal,incoming,host}, report={};
  // t_i = i*STEP + unknown phase + nonnegative delay. Subtract the
  // least observed offset. This is only a LOWER bound on schedule delay,
  // never the wall-clock camera-to-screen time.
  const offset=host.map(([s,t])=>t-(s-1)*step);
  const floor=Math.min(...offset);
  const late=offset.map(v=>v-floor);
  const peak=Math.max(...late);
  report.scheduleLowerBound={
    worstMs:+peak.toFixed(3),worstSeq:host[late.indexOf(peak)][0],
    beyond120:late.filter(x=>x>120.001).length
  };
  for(const [name,r] of Object.entries(groups)){
    const windows=[1,5,10].map(dt=>minimum(r,dt*1000));
    report[name]={mean:+(1000*(r.length-1)/(r.at(-1)[1]-r[0][1])).toFixed(3),windows};
  }
  // The trace clock is rounded to microseconds; report discrepancies explicitly.
  report.matchesClock=report.host.windows.every(({count},i)=>count===data.minimum[i]);
  report.byPhase={};
  for(const [name,lo,hi] of [['initial',1,538],['gap',538,560],['recovered',560,1180]]){
    const part=host.filter(([s])=>s>=lo&&s<=hi);
    let worst=0;
    for(let i=1;i<part.length;i++)if(part[i][1]-part[i-1][1]>worst){
      worst=part[i][1]-part[i-1][1];
      report.byPhase[name]={gapMs:+worst.toFixed(3),seq:[part[i-1][0],part[i][0]]};
    }
    report.byPhase[name].oneSecond=minimum(part,1000);
  }
  return report;
}
module.exports={minimum,statistics};
if(require.main===module){
  assert.equal(minimum([[1,0],[2,500],[3,1000],[4,1500]],1000).count,2);
  assert.equal(minimum([[1,0],[2,1100],[3,1500]],1000).count,0);
  assert.equal(minimum([[1,0],[2,1000]],1000).count,1);
  assert.equal(minimum([[1,0],[2,250]],1000),null);
  const [n,pin]=process.argv.slice(2);
  console.log(JSON.stringify(statistics(load(n,pin))));
}
