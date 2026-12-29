// Drive actual guided measurement code with a small DOM substitute and
// independent Python receipts. No desktop interaction or camera connection.
'use strict';
const fs=require('node:fs'),vm=require('node:vm'),path=require('node:path'),assert=require('node:assert/strict');
const code=fs.readFileSync(path.join(__dirname,'../../../software/host_pc/geometry_v11/studio/studio.js'),'utf8');
const source=code.slice(code.indexOf(' // BEGIN guided-turn'),code.indexOf(' async function keepVisit'));
assert.ok(source.includes('function recordTurn'));
const note=vm.runInNewContext('('+source.slice(source.indexOf(' function setupNote('),
  source.indexOf(' function showRepeat('))+')');
const testMemo={guided:true,total:3,summary:{ok:true},next_setup:{
  diagnostic_only:true,metric_authorized:false,accuracy_verified:false,simulated:true,
  views:[{reason:'slope'},{reason:'footprint'},{reason:'covered'}],status:'next_setup',
  suggested:{lift_mm:200,views:Array(3).fill({reason:'covered',roof_spread:true,wall_samples:true})}}};
assert.match(note(testMemo),/下组试拍.*第 2 次.*20 厘米.*复量距离/);
assert.equal(note({...testMemo,total:2}),'');
assert.equal(note({...testMemo,summary:{ok:false}}),'');
assert.equal(note({...testMemo,next_setup:{...testMemo.next_setup,metric_authorized:true}}),'');
testMemo.next_setup.suggested.lift_mm=-50;
assert.equal(note(testMemo),'');
const {legacy,turns:records,controls}=JSON.parse(fs.readFileSync(0,'utf8'));
const noop=()=>{},dom={open:false,classList:{toggle:noop}};
const canvas={style:{},setAttribute:noop,getContext:()=>new Proxy({},{get:()=>noop})};
let pending=null,saving=null,comparing=false,stopped=null;
let posts=0, start=0, now=1, message='', result='', s, race=false, move=false;
const frame=(r,id)=>{
 const m=structuredClone(r.m);
 m.origin='hardware';m.live=true;m.accuracy_verified=false;
 m.frame.id=id;m.frame.crc=500+id;
 return {m,spatialKind:'cuboid',box:m.box};
};
const sx={
  console, document:{addEventListener:noop, createElement:()=>canvas,hidden:false},$:()=>dom,set:noop,
  generation:3,trial:null,cloud:false,archive:false,snapshot:false,trialView:false,front:null,
  busy:false,age:()=>1,lastOK:1,withdrawAt:215,currentLive:()=>true,shown:frame(records[0],1),
  repeatState:null,lock:v=>{s.busy=v},write:m=>{message=m},why:m=>m,wait:async()=>{},
  when:()=>now,table:t=>t,fmt:n=>String(n),nicePercent:n=>String(n),dialog:t=>{result=t},
  request:async (url,o)=>{
    const r=records[posts];
    if(url==='/do/compare-stop'){
      stopped=o.headers['X-Front'];
      return {m:{stopped:true}};
    }
    if(url==='/do/measure'||url==='/do/compare'){
      assert.equal(url, comparing?'/do/compare':'/do/measure');
      if(comparing)assert.equal(o.headers['X-Front'],posts?records[posts-1].receipt.next:'aimed');
      start++;
      assert.equal(o.method,'POST');
      return {m:{phase:'running',request:r.m.request}};
    }
    if(url==='/state'){
      if(pending)await pending;
      return {m:{phase:'ready',request:r.m.request,has_report:true}};
    }
    if(url.startsWith('/observation?')){
      if(race)s.generation++;
      if(move)s.shown=frame(controls[2],9876);
      return {m:r.m,raw:true};
    }
    assert.equal(url,'/repeat');
    assert.equal(o.headers['X-Upright'],'confirmed');
    assert.equal(o.headers['X-Series'],posts?records[posts-1].receipt.next:'aimed');
    assert.equal(o.headers['X-Observation'],r.m.request);
    posts++;
    if(saving)await saving;
    return {m:r.receipt};
  }
};
s=vm.createContext(sx);
vm.runInContext(source,s);
let id=1;
async function feed(i,count,options={}){
 for(let k=0;k<count;k++){
   s.shown=frame(options.control??records[i],options.repeated?id:id++);
   if(options.partial)s.shown.spatialKind=null;
   now+=26;s.onTurnFrame();
   if(s.busy)await new Promise(setImmediate);
 }
}
async function whileReading(mode){
  s.dropRepeat();
  race=move=false;posts=start=0;result='';message='';
  s.shown=frame(records[0],id++);
  let finish;
  pending=new Promise(resolve=>{finish=resolve});
  s.startTurns();
  await feed(0,13);
  assert.equal(start,1);assert.ok(s.busy);
  const task=pending;
  if(mode==='away'){
    await feed(0,4,{control:records[1]});
  }else if(mode==='glitch'){
    await feed(0,1,{control:records[1]});
  }else{
    // Advance the fake monotonic clock, not wall time. The receiver keeps
    // delivering fresh frames even when there is no usable model.
    await feed(0,2,{partial:true});
    now+=mode==='short'?300:16000;
    if(mode!=='reacquire')await feed(0,1,{partial:true});
  }
  await feed(0,3);
  finish();await task;
  await new Promise(setImmediate);
  pending=null;
  assert.equal(s.busy,false);
  if(mode==='short'||mode==='glitch'){
    assert.equal(posts,1,message);
    assert.equal(s.repeatState.total,1);
  }else{
    assert.equal(posts,0,'stale observation was added for '+mode);
    assert.equal(s.repeatState,null);
    assert.ok(message.includes(mode==='away'?'移动':'15 秒'),message);
  }
}
// A /repeat response may complete after the server has advanced its token.
// The UI must discard it if the current box has gone away, including when
// the late response is the very last one that would normally open a report.
async function whileSaving(mode,step=0){
  s.dropRepeat();
  race=move=false;posts=start=0;result='';message='';
  s.shown=frame(records[0],id++);
  s.startTurns();
  for(let i=0;i<step;i++){
    await feed(i,28);
    assert.equal(s.repeatState?.total,i+1,message);
  }
  let finish;
  saving=new Promise(resolve=>{finish=resolve});
  await feed(step,30);
  assert.equal(posts,step+1,message);
  assert.ok(s.busy);
  if(mode==='missing')await feed(step,2,{partial:true});
  if(mode==='moved')await feed(step,1,{control:records[(step+1)%3]});
  if(mode==='generation'){
    s.shown.m.rx_generation++;
    s.onTurnFrame();
  }
  if(mode==='restored'){
    await feed(step,1,{partial:true});
    await feed(step,3);
  }
  const task=saving;
  finish();await task;
  await new Promise(setImmediate);
  saving=null;
  assert.equal(s.busy,false);
  if(mode==='restored'){
    assert.equal(s.repeatState?.total,step+1,message);
    assert.equal(Boolean(result),step===2);
  }else{
    assert.equal(result,'','late report for '+mode);
    assert.equal(s.repeatState?.total??0,0,'late token for '+mode+' at '+(step+1));
    assert.match(message,/停止|改变/);
  }
}
(async()=>{
 const memo={...legacy[0].receipt,wall_coverage:[{diagnostic_only:true,verified_depth:false,
    sufficient:false,limited_face:'short',direction:'across',min_fraction:.1733,count_min:406}]};
 assert.equal(s.faceNote({...memo,guided:false}),'');
 assert.equal(s.faceNote({...memo,total:2}),'');
 assert.equal(s.faceNote({...memo,wall_coverage:[{...memo.wall_coverage[0],verified_depth:true}]}),'');
 assert.equal(s.faceNote({...memo,wall_coverage:[{...memo.wall_coverage[0],min_fraction:NaN}]}),'');
 assert.equal(s.faceNote({...memo,wall_coverage:[{...memo.wall_coverage[0],sufficient:true}]}),'');
 assert.ok(s.faceNote(memo).includes('窄面横向可覆盖约 17.3%'));
 assert.ok(s.repeatTurn(memo,true).includes('绕箱底中心'));
 assert.ok(s.repeatTurn(memo,true).includes('取景估计'));
 assert.ok(s.repeatTurn(memo,true,22.6).includes('当前约 23°'));
 assert.ok(s.repeatTurn(memo,true,22.6).includes('宽面正对为 0°'));
 assert.ok(s.repeatTurn(memo).includes('第三个角度'));
 const narrow={...memo,next_view:{...memo.next_view,angle_deg:23,bearing_window_deg:[33,44],
    future_opening:false,third_min_face_px:null,aim_deg:[36,40]}};
 assert.ok(s.repeatTurn(narrow,true,29).includes('转约 23°'));
 assert.ok(s.repeatTurn(narrow,true,29).includes('36°～40°'));
 assert.ok(s.repeatTurn(narrow,true,29).includes('还需核对第三个角度'));
 assert.ok(!s.repeatTurn(narrow).includes('预计还能'));
 assert.equal(s.repeatTurn({...narrow,guided:false}),'');
 for(const invalid of [[36,60],[36,37],[-1,37],{},'oops']){
   const bad={...narrow,next_view:{...narrow.next_view,aim_deg:invalid}};
   assert.ok(s.repeatTurn(bad).includes('33°～44°'));
 }
 assert.ok(!s.repeatTurn(memo,true,NaN).includes('当前约'));
 for(const band of [null,[10,NaN],[30,15],[0,91],[-1,40]]){
   const bad={...memo,next_view:{...memo.next_view,bearing_window_deg:band}};
   assert.ok(!s.repeatTurn(bad,true,21).includes('建议停在'));
 }
 assert.ok(s.faceNote(memo,true).includes('不代表实际尺寸误差'));
 const measured=r=>s.turnSample(r.m,r.m.box);
 const [origin,next]=records.map(measured),[front,early,wrong,clipped]=controls.map(measured);
 assert.equal(front.sight,'short');
 assert.equal(clipped.sight,'edge');
 assert.ok(s.turnFresh(early,[origin])&&early.sight==='');
 assert.ok(Math.abs(wrong.angle-next.angle)<1e-8&&!s.turnStable(wrong,next));
 assert.equal(s.turnArrival({prior:[origin],target:records[0].receipt.next_view},wrong),'rotate');
 assert.equal(s.turnArrival({prior:[origin],target:null},next),'plan');
 assert.ok(s.repeatTurn(records[0].receipt,true).includes('±2°'));
 s.startTurns();
 await feed(0,18,{partial:true});
 await feed(0,18,{repeated:true});
 await feed(0,22,{control:controls[0]});
 await feed(0,22,{control:controls[3]});
 assert.equal(start,0);
 assert.equal(posts,0);
 await feed(0,18); assert.equal(posts,1,message);
 await feed(0,30); assert.equal(posts,1);
 await feed(1,22,{control:controls[1]});
 await feed(1,22,{control:controls[2]});
 assert.equal(start,1,'new bearing but insufficient turn or opposite direction');
 assert.equal(posts,1);
 await feed(1,22); assert.equal(posts,2,message);
 await feed(0,30); assert.equal(posts,2);
 await feed(2,22); assert.equal(posts,3,message);
 assert.equal(start,3);
 assert.ok(result.includes('跨度通过'),result);
 assert.equal(s.repeatState.total,3);
 s.dropRepeat();comparing=true;posts=start=0;s.startTurns(true);
 await feed(0,20);
 assert.equal(posts,1,message);
 s.dropRepeat();
 assert.equal(stopped,records[0].receipt.next);
 stopped=null;posts=start=0;s.startTurns(true);
 for(let i=0;i<3;i++)await feed(i,24);
 assert.equal(posts,3,message);
 assert.ok(s.repeatState.compareRequested);
 assert.equal(stopped,null);
 comparing=false;
 s.dropRepeat();s.startTurns();move=true;posts=0;
 await feed(0,18);
 assert.equal(posts,0);
 assert.equal(s.repeatState,null);
 assert.ok(message.includes('取景已改变'),message);
 move=false;
 s.dropRepeat();s.startTurns();race=true;posts=0;
 await feed(0,18);
 assert.equal(posts,0);
 assert.equal(s.repeatState,null);
 assert.ok(message.includes('停止'),message);
 for(const mode of ['lost','reacquire','away','short','glitch'])await whileReading(mode);
 for(const step of [0,1,2]){
   for(const mode of ['missing','moved','generation','restored'])await whileSaving(mode,step);
 }
 console.log('PASS pending measurement and delayed receipts at all 3 stops, including short recoveries.');
 console.log('PASS same-item guided session, 3 unique automatic measurements, clipped/duplicate/stale frames excluded.');
})().catch(e=>{console.error(e);process.exitCode=1});
