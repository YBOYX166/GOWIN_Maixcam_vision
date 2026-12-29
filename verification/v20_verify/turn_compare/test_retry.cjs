// Exercise the actual guided-turn controller with a virtual clock and cuboids.
// No network, images, browser, native libraries or Python fixture generation.
'use strict';
const assert=require('node:assert/strict'), fs=require('node:fs'), vm=require('node:vm');
const path=require('node:path');
const code=fs.readFileSync(path.resolve(__dirname,'../../../software/host_pc/geometry_v11/studio/studio.js'),'utf8');
const source=code.slice(code.indexOf(' // BEGIN guided-turn'),code.indexOf(' async function keepVisit'));
assert(source.includes('function lastTurnCorrection'));
const cam={fx:615,fy:615,cx:320,cy:240,baseline_mm:30,d_cx:0},dims=[260,160,150];
function sample(angle,id,x=15){
  const t=angle*Math.PI/180,c=Math.cos(t),s=Math.sin(t);
  const corners=Array.from({length:8},(_,i)=>{
    const u=i&2?130:-130,v=i&4?80:-80;
    return [x+c*u-s*v,i&1?-75:75,900+s*u+c*v];
  });
  return {cam,box:{dims,corners},origin:'inspection',live:false,mode:'measure',outcome:'solid',
    frame:{id,crc:10000+id,cal:1,epoch:99,generation:2},rx_generation:4,capture_class:42,
    request:'shot'+id,accuracy_verified:false,
    evidence:{solver:'v19_refine',visibility:'checked',used_reference:false}};
}
function cue(from,to){
  return {angle_deg:Math.abs(to-from),away:to>from?'right':'left',tolerance_deg:2,
    stop_deg:[Math.abs(to)-2,Math.abs(to)+2],simulated:true,feedback_required:true,
    support_checked:true,accuracy_verified:false,min_face_px:24,separation_deg:18};
}
function series(sign=1){
  const angles=[27*sign,67*sign,47*sign];
  return angles.map((angle,i)=>{
    const m=sample(angle,327+160*i);
    const receipt={phase:'recorded',total:i+1,guided:true,feedback:true,repeat_only:true,
      accuracy_verified:false,next:i<2?'token'+i:'',frames:[327,487,647].slice(0,i+1),
      mm:angles.slice(0,i+1).map(()=>dims),bearings:angles.slice(0,i+1).map(Math.abs)};
    if(i<2)receipt.next_view=cue(angle,angles[i+1]);
    else receipt.summary={ok:true,span_pct:[0,0,0],median_mm:dims,median_volume_cm3:6240,
      show_model:false,views_deg:receipt.bearings,angle_deg:40,ratio:1};
    return {m,receipt};
  });
}

// Also run the unmodified pre-existing UI tests on the same synthetic poses.
function legacyTests(){
  const run=(name,data)=>process.stdout.write(require('node:child_process').execFileSync(
    process.execPath,[path.resolve(__dirname,'..',name)],{input:JSON.stringify(data),encoding:'utf8'}));
  const turns=series(),legacy=series(),old=legacy[0].receipt;
  old.feedback=false;
  old.next_view={...old.next_view,bearing_window_deg:[36,44],future_opening:true};
  const controls=[0,43,-67,27].map((angle,i)=>({m:sample(angle,701+i,i===3?-330:15)}));
  run('multiview/test_turn_ui.cjs',{turns,legacy,controls});
  const opening=[0,42].map(angle=>{
    const start={...sample(angle,120),live:true,origin:'hardware'};
    start.solid={initial:116,box:start.box};
    const rotation={...start,phase:'position',initial:116,total:0,age_ms:12,
      diagnostic_only:true,metric_authorized:false,anchor:start.box,
      setup:{...cue(angle,27),first_unrecorded:true,future_turns:2}};
    return {start,rotation,turns};
  });
  run('first_view/handoff.cjs',opening);
}

function harness({compare=false,sign=1,miss=44.5,retry=47.5,hold=0,repeatFrame=false,second=false}={}){
  const views=series(sign),calls=[],posts=[],stops=[],messages=[];
  let now=1,id=10,reading=null,resume,report='';
  const noop=()=>{},dom={open:false,classList:{toggle:noop}};
  const gate=new Promise(resolve=>{resume=resolve});
  const live=angle=>{
    const m={...sample(angle,++id),origin:'hardware',live:true};
    return {m,box:m.box,spatialKind:'cuboid'};
  };
  const s=vm.createContext({
    document:{addEventListener:noop,hidden:false},$:()=>dom,set:noop,generation:3,trial:null,
    cloud:false,busy:false,age:()=>1,lastOK:1,withdrawAt:215,currentLive:()=>true,
    shown:live(27*sign),repeatState:null,lock:v=>{s.busy=v},write:m=>messages.push(m),
    why:m=>m,wait:async()=>{},when:()=>now,table:t=>t,fmt:String,nicePercent:String,
    dialog:title=>{report=title},
    request:async(url,options)=>{
      if(url==='/do/compare-stop'){stops.push(options.headers['X-Front']);return {m:{stopped:true}}}
      if(url==='/do/measure'||url==='/do/compare'){
        assert.equal(url,compare?'/do/compare':'/do/measure');
        const token=posts.length?'token'+(posts.length-1):'aimed';
        if(compare)assert.equal(options.headers['X-Front'],token);
        calls.push(token);
        if(second&&calls.length===2)reading=sample(69.5*sign,400);
        else if(second||calls.length<=2)reading=views[posts.length].m;
        else reading=calls.length===3?sample(miss*sign,578):sample(retry*sign,repeatFrame?578:647);
        return {m:{phase:'running',request:reading.request}};
      }
      if(url==='/state'){
        if(hold===calls.length)await gate;
        return {m:{phase:'ready',request:reading.request,has_report:true}};
      }
      if(url.startsWith('/observation?'))return {m:reading,raw:true};
      assert.equal(url,'/repeat');
      assert.equal(options.headers['X-Series'],posts.length?'token'+(posts.length-1):'aimed');
      assert.equal(options.headers['X-Observation'],reading.request);
      posts.push(reading.frame.id);
      const receipt=structuredClone(views[posts.length-1].receipt);
      receipt.bearings[posts.length-1]=s.turnSample(reading,reading.box).angle;
      return {m:receipt};
    }
  });
  vm.runInContext(source,s);
  const session=()=>vm.runInContext('turning',s);
  async function feed(angle,n=1,opts={}){
    for(let k=0;k<n;k++){
      if(!opts.same)s.shown=live(sign*angle);
      if(opts.lost)s.shown.spatialKind=null;
      now+=26;s.onTurnFrame();
      if(s.busy)await new Promise(setImmediate);
    }
  }
  s.startTurns(compare);
  async function enter(angle=45.5){
    await feed(27,28);await feed(67,28);await feed(angle,28);
    assert.deepEqual(posts,[327,487],messages.at(-1));
    assert.equal(s.repeatState.total,2);
    assert.equal(s.repeatState.next,'token1');
    assert.equal(calls.length,3);
    assert.equal(session().started,1);
  }
  return {s,feed,enter,calls,posts,stops,session,resume,skip:ms=>{now+=ms},
    last:()=>messages.at(-1),report:()=>report};
}

(async()=>{
  for(const sign of [1,-1])for(const compare of [false,true]){
    const h=harness({sign,compare});
    await h.enter();
    assert.match(h.last(),/前两次已保留.*多了 2\.5°/);
    assert.match(h.last(),sign>0?/右端往远处/:/左端往远处/);
    assert(!h.s.busy);
    assert(!h.session().reading&&!h.session().conflict&&!h.session().anchor);
    await h.feed(45.5,40);
    for(let i=0;i<20;i++){
      await h.feed(45.1);await h.feed(46.3);
    }
    await h.feed(47.5,3);await h.feed(47.5,16,{same:true});
    await h.feed(45.5,4);
    assert.equal(h.calls.length,3,'jitter, a transient or a frozen frame retriggered');
    await h.feed(47.5,9);
    assert.equal(h.calls.length,3,'stability timer must start anew');
    await h.feed(47.5,5);
    assert.deepEqual(h.calls,['aimed','token0','token1','token1']);
    assert.deepEqual(h.posts,[327,487,647],h.last());
    assert.deepEqual(h.stops,[]);
    assert.match(h.report(),/跨度通过/);
  }
  for(const sign of [1,-1])for(const compare of [false,true]){
    const h=harness({second:true,sign,compare});
    await h.feed(27,28);await h.feed(68.5,28);
    assert.deepEqual(h.posts,[327]);
    assert.match(h.last(),/第一次已保留.*第二次.*多了 2\.5°/);
    assert.match(h.last(),sign>0?/左端往远处/:/右端往远处/);
    await h.feed(68.5,28);await h.feed(68,14);
    assert.deepEqual(h.calls,['aimed','token0']);
    await h.feed(67,16);
    assert.deepEqual(h.posts,[327,487],h.last());
    assert.equal(h.session().adjust,null);
    assert.equal(h.session().started,1);
    await h.feed(47,30);
    assert.deepEqual(h.posts,[327,487,647],h.last());
    assert.deepEqual(h.calls,['aimed','token0','token0','token1']);
    assert.deepEqual(h.stops,[]);
    assert.match(h.report(),/跨度通过/);
  }
  const short=harness({miss:49.5,retry:46.5});
  await short.enter(48.5);
  assert.match(short.last(),/少了 2\.5°.*左端/);
  await short.feed(46.5,15);
  assert.deepEqual(short.posts,[327,487,647]);
  for(const failure of ['expiry','lost','restart','stop','stale']){
    const h=harness({compare:true,repeatFrame:failure==='stale'});
    await h.enter();
    if(failure==='expiry')h.skip(180000);
    if(failure==='lost')h.skip(15001);
    if(failure==='restart')h.s.generation++;
    if(failure==='stop')h.s.dropRepeat();
    await h.feed(47.5,15);
    assert.equal(h.session(),null,failure);
    assert.equal(h.s.repeatState,null);
    assert.deepEqual(h.stops,['token1']);
    assert.deepEqual(h.posts,[327,487]);
    assert.equal(h.calls.length,failure==='stale'?4:3);
  }
  for(const hold of [3,4]){
    const h=harness({hold,compare:true});
    await h.enter();
    if(hold===4)await h.feed(47.5,18);
    assert(h.s.busy);
    await h.feed(32,2); // physical motion while the solver is running
    h.resume();await new Promise(setImmediate);
    assert.equal(h.session(),null);
    assert(!h.s.busy);
    assert.deepEqual(h.posts,[327,487]);
    assert.deepEqual(h.stops,['token1']);
    assert.equal(h.report(),'');
  }
  console.log('PASS second/third angle correction, retained visits, jitter, expiry, stale and pending requests');
  if(process.argv.includes('--legacy'))legacyTests();
})().catch(err=>{console.error(err);process.exitCode=1});
