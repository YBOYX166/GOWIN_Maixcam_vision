// Use the real guided-turn controller, a clock and Python service receipts.
// No browser, camera or loopback socket is opened.
'use strict';
const fs=require('node:fs'),vm=require('node:vm'),path=require('node:path'),assert=require('node:assert/strict');
const code=fs.readFileSync(path.join(__dirname,'../../../software/host_pc/geometry_v11/studio/studio.js'),'utf8');
const source=code.slice(code.indexOf(' // BEGIN guided-turn'),code.indexOf(' async function keepVisit'));
assert.ok(source.includes('async function preposition'));
const cases=JSON.parse(fs.readFileSync(0,'utf8'));
const noop=()=>{},dom={open:false,classList:{toggle:noop}};
const canvas={style:{},setAttribute:noop,getContext:()=>new Proxy({},{get:()=>noop})};

async function exercise(item,mode='ok'){
 let message='',summary='',now=10,reads=0,posts=0,requests=0;
 let id=150,active=-1,delay=null,s,posted=false,rejected=false;
 const wait=()=>new Promise(resolve=>setImmediate(resolve));
 function packet(source){
   const m=structuredClone(source);
   m.origin='hardware';m.live=true;m.accuracy_verified=false;
   m.frame.id=++id;m.frame.crc=500+id;m.solid??={initial:id-12};
   return {m,spatialKind:'cuboid',box:m.box??m.solid.box};
 }
 const sx={
   document:{addEventListener:noop,createElement:()=>canvas,hidden:false},$:()=>dom,set:noop,
   generation:3,trial:null,cloud:false,archive:false,snapshot:false,trialView:false,front:null,
   busy:false,age:()=>1,lastOK:1,withdrawAt:215,currentLive:()=>true,shown:packet(item.start),
   repeatState:null,lock:v=>{s.busy=v},write:m=>{message=m},why:m=>m,wait:async()=>{},
   when:()=>now,table:t=>t,fmt:n=>String(n),nicePercent:n=>String(n),dialog:t=>{summary=t},
   request:async(url,o)=>{
     if(url==='/first-view'){
       requests++;
       assert.equal(o.method,'POST');
       assert.equal(o.headers['X-Upright'],'confirmed');
       const d=structuredClone(item.rotation);
       d.frame.id=id;d.frame.crc=500+id;
       if(mode==='late')now+=260;
       if(mode==='epoch')d.frame.epoch=98;
       if(mode==='crc')d.frame.crc++;
       if(mode==='seed')d.initial++;
       if(mode==='outdated')d.frame.id-=2;
       if(mode==='authority')d.metric_authorized=true;
       if(mode==='token')d.next='do-not-save';
       if(mode==='failure')throw Error('no response');
       if(mode==='away')await new Promise(r=>{delay=r});
       return {m:d};
     }
     const row=active===-1?{m:{...structuredClone(item.start),box:item.start.solid.box,live:false,
       origin:'inspection',mode:'measure',outcome:'solid',request:'try',
       evidence:{solver:'v19_refine',visibility:'checked',used_reference:false}}}:item.turns[active];
     if(url==='/do/measure'){reads++;return {m:{phase:'ready',request:row.m.request,has_report:true}}}
     if(url.startsWith('/observation?'))return {m:row.m,raw:true};
     assert.equal(url,'/repeat');
     assert.equal(o.headers['X-Series'],posts?item.turns[posts-1].receipt.next:'aimed');
     if(active===-1){
       assert.ok(!rejected);rejected=true;
       return {m:{phase:'rejected',reason:'aim_no_route'}};
     }
     assert.equal(active,posts);
     assert.ok(posted);
     posts++;
     return {m:row.receipt};
   }
 };
 s=vm.createContext(sx);
 vm.runInContext(source,s);
 async function feed(source,n){
   for(let i=0;i<n;i++){
     s.shown=packet(source);now+=26;s.onTurnFrame();
     await wait();
   }
 }
 s.startTurns();
 await feed(item.start,18);
 assert.equal(posts,0);
 assert.equal(s.repeatState,null);
 assert.equal(requests,1,message);
 const thin=item.start.solid.box.corners[0][2]===item.start.solid.box.corners[2][2];
 assert.equal(reads,thin?0:1);
 if(mode==='away'){
   assert.ok(delay);await feed(item.turns[0].m,1);
   await feed(item.start,1);delay();await wait();
 }
 const setup=vm.runInContext('turning?.setup',s);
 if(mode!=='ok'){
   assert.ok(!setup,mode+' was incorrectly accepted');
   assert.equal(summary,'');
   return;
 }
 assert.ok(setup,message);
 assert.ok(message.includes('0 / 3')&&message.includes('转'),message);
 assert.equal(summary,'');
 await feed(item.start,32);
 assert.equal(reads,thin?0:1,'the initial view was counted');
 // Turning the wrong way cannot submit a request.
 await feed(cases[1].start,25);
 assert.equal(requests,1);
 assert.equal(reads,thin?0:1);
 posted=true;
 for(active=0;active<3;active++){
   await feed(item.turns[active].m,31);
   assert.equal(posts,active+1,message);
   assert.equal(s.repeatState.total,active+1);
   assert.equal(vm.runInContext('turning?.setup??null',s),null);
 }
 assert.equal(requests,1);
 assert.match(summary,/跨度通过/);
 assert.deepEqual(s.repeatState.frames,[327,487,647]);
}

(async()=>{
 for(const row of cases)await exercise(row);
 for(const mode of ['late','epoch','crc','seed','outdated','authority','token','failure','away']){
   await exercise(cases[0],mode);
 }
 console.log('PASS pre-positioning and first static refusal, 3 fresh stops, 9 invalid advisories discarded');
})().catch(err=>{console.error(err);process.exitCode=1});
