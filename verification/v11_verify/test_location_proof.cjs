// Every input is synthetic. Optional loopback serves the same fixture to
// exercise header arrival without passing 2.25 MB per reply through CDP.
'use strict';
const assert = require('node:assert/strict');
const {crc32}=require('node:zlib');
const {chromium}=require('playwright'),fs=require('fs'),path=require('path');
(async()=>{
const b=await chromium.launch({channel:'msedge',headless:true});
let loopback=null;
try{
const ctx=await b.newContext({viewport:{width:1440,height:900}});
const h=path.resolve(__dirname,'../../software/host_pc/geometry_v11/studio');
const cam={fx:600,fy:600,cx:320,cy:240,baseline_mm:30,d_cx:0};
let suspended=false;
const pipeline=process.argv.includes('--pipeline');
const lead=process.argv.includes('--lead');
const dropout=process.argv.includes('--dropout');
if(dropout)assert(process.argv.includes('--xyz')&&process.argv.includes('--loopback'));
if(lead)assert(pipeline&&process.argv.includes('--xyz'));
let injection='';
let frame=200;const useXYZ=process.argv.includes('--xyz');
let poseCase='';
function mockPose(m){
 const {corners,left,right,xyz}=mockReport().box;
 const p={corners,left,right,xyz,frame:m.frame.id,crc,measured_frame:m.frame.id,
   initial:12,key_frame:51,metric_ready:false,fresh:true,hidden_inferred:true,
   evidence:{measured:[65,52,0],lines:5,native_px:.07,contour_px:.22,fold_gain_px:.32}};
 m.solid={pose:p,state:'checking'};
 if(poseCase==='stale')p.frame--;
 if(poseCase==='crc')p.crc++;
 if(poseCase==='old')p.fresh=false;
 if(poseCase==='illegal')p.dims=[290,80,178];
 if(poseCase==='eye')p.right[2][0]+=8;
 if(poseCase==='weak')p.evidence.measured=[30,0,0];
 if(poseCase==='flat')p.evidence.fold_gain_px=0;
 if(poseCase==='center')p.xyz[1]+=11;
}
const raw=Buffer.alloc(640*480*7);
for(let j=0;j<480;j++)for(let i=0;i<640;i++){
 const k=(j*640+i)*7;
 for(const o of [0,1]){
  const v=(i+o*30>175&&i+o*30<465&&j>151&&j<329)?42+((i+o*30)%55<1)*47:113+Math.floor(i*.05+j*.09);
  raw[k+o]=raw[k+o+2]=v;
 }
 raw.writeUInt16LE((raw[k]<102?30:11)*64,k+4);
 // The upper quarter of the image (3,200 complete groups) has no
 // axial support. The centre validation patch remains fully supported.
 raw[k+6]=useXYZ&&j<120?194:195;
}
const crc=crc32(raw),hw={x0:204,y0:158,x1:379,y1:280,x_mm:-60,y_mm:-25,z_mm:600};
const corners=[[-145,-89,600],[145,-89,600],[145,89,600],[-145,89,600]];
const pts=Buffer.alloc(1599*64);
for(let j=0;j<1599*8;j++){
 const i=24*j+9,q=raw.readUInt16LE(i*7+4),k=j*8;
 pts[k]=i%192;pts[k+1]=raw[i*7+6];
 const z=cam.baseline_mm*64/q;
 const conv=v=>Math.sign(v)*Math.round(4*Math.abs(v)*z);
 pts.writeInt16BE(conv(i%640-cam.cx),k+2);
 pts.writeInt16BE(conv(Math.floor(i/640)-cam.cy),k+4);
 pts.writeUInt16BE(conv(cam.fx),k+6);
}
const proj=n=>corners.map(([x,y,z])=>[x+320-n*30,y+240]);
const plane={corners,xyz:[0,0,600],normal:[0,0,1],observed:[290,178],left:proj(0),right:proj(1)};
let rid=0,posted=0;
const bench=process.argv.includes('--repeat');
function mockReport(){
  const points=Array.from({length:8},(_,i)=>[(i&2)?145:-145,(i&1)?-89:89,(i&4)?680:600]);
  const project=k=>points.map(([x,y,z])=>[320+600*(x-k*30)/z,240+600*y/z]);
  const shape={dims:[290,80,178],volume_cm3:4129.6,xyz:[0,0,640],rig_range_mm:640.18,
    method:'top',accuracy_verified:false,corners:points,left:project(0),right:project(1)};
  return {cam,origin:'inspection',accuracy_verified:false,frame:{id:rid*20,epoch:99,crc},live:false,request:String(rid),
    mode:'measure',outcome:'solid',box:shape,trusted:100,invalid:0,sectors:[0,1,2,1,2],
    evidence:{route:'review',visibility:'checked'},boundary:{applied:false},
    contact:{kind:'contact',model:shape,applied:true,delta_mm:1.8}};
}
function simplePacket(val){
  const m=Buffer.from(JSON.stringify(val)),n=Buffer.alloc(4);
  n.writeUInt32LE(m.length);
  return {body:Buffer.concat([n,m,raw]),contentType:'application/octet-stream'};
}
async function benchMock(r,a){
 if(a==='/do/measure')return r.fulfill({json:{phase:'ready',request:String(++rid),has_report:true}});
 if(a==='/observation')return r.fulfill(simplePacket(mockReport()));
 if(a==='/repeat'){
   const h=r.request().headers();
   assert.equal(h['x-upright'],'confirmed');
   assert.equal(h['x-series'],posted?'key'+posted:'start');
   assert.equal(h['x-observation'],String(rid));
   assert.equal(r.request().postData(),null);
   posted++;
   const j={frames:Array.from({length:posted},(_,i)=>(i+1)*20),mm:Array.from({length:posted},()=>mockReport().box.dims),
      phase:'recorded',total:posted,next:'key'+posted,repeat_only:true,accuracy_verified:false};
   if(posted===3)j.summary={ok:true,median_mm:[290,80,178],median_volume_cm3:4129.6,
       span_pct:[0,0,0],angle_deg:23,ratio:1.25};
   return r.fulfill({json:j});
 }
 return r.fulfill({status:404});
}
async function repeatButtons(page){
 page.setDefaultTimeout(13000);
 const click=id=>page.click('#'+id);
 await click('repeatView');
 assert.equal(await page.locator('#dialogActions button').count(),0);
 await click('dismiss');
 for(const w of [1440,1280,390]){
   await page.setViewportSize({width:w,height:855});
   await click('measure');
   await page.waitForFunction(()=>studioStatus().snapshot&&studioStatus().cube).catch(async e=>{
     console.log('synthetic report',w,await page.locator('#notice').innerText());throw e;
   });
   await click('checkContact');
   assert.equal(await page.locator('#modelTitle').textContent(),'接地对照');
   await click('repeatView');
   assert(!((await page.locator('#dialogActions').textContent()).includes('确认')));
   await click('dismiss');
   await click('checkContact');
   assert.equal(await page.locator('#modelTitle').textContent(),'保留初始解');
   await click('repeatView');
   assert((await page.locator('#sheetText').textContent()).includes('三次取中位数'));
   await page.locator('#dialogActions button').last().click();
   const expected=[1440,1280,390].indexOf(w)+1;
   await page.waitForFunction(n=>studioStatus().repeatCount===n,expected);
   assert.equal(posted,expected);
   const overflow=await page.evaluate(()=>document.documentElement.scrollWidth-window.innerWidth);
   assert(overflow<3,'horizontal overflow '+overflow);
   if(posted!==3)await page.waitForFunction(()=>!studioStatus().snapshot&&studioStatus().source==='hardware');
 }
 assert.equal(await page.locator('#sheetTitle').textContent(),'同箱复测 · 三次一致');
 assert((await page.locator('#sheetText').textContent()).includes('4.130 L'));
 await click('dismiss');await click('repeatView');
 await page.locator('#dialogActions button').last().click();
 assert.equal((await page.evaluate(()=>studioStatus())).repeatCount,0);
 await click('return');
 await page.waitForFunction(()=>!studioStatus().snapshot&&studioStatus().source==='hardware');
 assert(!await page.isVisible('#checkContact'));
 await page.setViewportSize({width:1440,height:900});
 console.log('PASS view transitions, confirmation, three distinct static reports and summary');
}
// Exercise the new controls in the isolated browser. No real endpoint exists.
const trial=process.argv.includes('--motion');
let round=0,cue=0,cancelled=0;
const program=['before','slide','still','remove','empty'];
function traceFixture(r,a){
 if(r.request().method()!=='POST')return r.fulfill({status:403});
 if(a==='/motion/start'){round++;cue=0}
 if(a==='/motion/stop/'+round){cancelled++;return r.fulfill({json:{state:'stopped'}})}
 if(a==='/motion/pulse/'+round&&round!==2)cue++;
 if(cue>=program.length*2){
    const steps=program.map((name,i)=>({name,analysed:100,faces:20,boxes:i===4?0:2,
      longest:2,id_skips:1,first_ms:500,fresh_seed_ms:740,reasons:{floor:5}}));
    return r.fulfill({json:{state:'done',valid:true,steps,flags:[]}});
 }
 return r.fulfill({json:{state:'active',sequence:round,elapsed_ms:cue*2000,
     remaining_ms:3000,phase:program[Math.floor(cue/2)],analysed:30,boxes:15}});
}
async function movement(page){
 const start=page.locator('#startMotion');
 const before=await page.evaluate(()=>studioStatus().id);
 // Observe inside the renderer. Polling from the driver can miss short
 // prompts while a verification build is using the other CPU cores.
 await page.evaluate(()=>{
   const node=document.getElementById('cueName'), seen=[];
   const monitor=new MutationObserver(()=>{
     const text=node.textContent;
     if(!document.getElementById('motionCue').hidden && text!=='准备' &&
        text!==seen.at(-1))seen.push(text);
   });
   monitor.observe(node,{childList:true,subtree:true,characterData:true});
   window.finishCues=()=>{monitor.disconnect();return seen;};
 });
 await start.click();await page.locator('#dialogActions button').first().click();
 await page.waitForSelector('#motionCue:not([hidden])',{timeout:4500});
 await page.waitForFunction(()=>document.getElementById('motionTable') ||
      document.getElementById('motionCue').hidden,null,{timeout:6500});
 assert.deepEqual(await page.evaluate(()=>window.finishCues()),['静置','横移','再静置','取走','空场']);
 await page.waitForSelector('#motionTable',{timeout:3500});
 const output=await page.locator('#sheetText').innerText();
 assert(output.includes('0.50 秒')&&output.includes('0.74 秒')&&output.includes('0 / 100')&&output.includes('地面'));
 assert((await page.evaluate(()=>studioStatus().id))>before);
 assert.equal(await page.locator('#motionTable tr').count(),6);
 await page.locator('#dialogActions button').first().click();
 await page.waitForSelector('#stopMotion',{timeout:3500});
 await page.click('#stopMotion');
 await page.waitForFunction(()=>document.getElementById('motionCue').hidden&&!document.getElementById('hold').inert);
 await page.waitForTimeout(260);
 assert.equal(cancelled,1);
 assert.equal(round,2);
 assert.equal(await page.isVisible('#motionCue'),false);
 console.log('PASS five synthetic movement cues, results, continuing frames and cancellation');
}
let host='127.0.0.1:18900';
async function fixture(r){
 const url=new URL(r.request().url()),a=url.pathname;
 if(url.host!==host)return r.abort();
 if(['/','/studio.css','/space.js','/studio.js','/location-proof.js','/xyz.js','/packing.js','/gauge.js',
     '/frame-packet.js','/ruler.css','/ruler.js','/q6-heat.js'].includes(a))
   return r.fulfill({body:fs.readFileSync(path.join(h,a==='/'?'index.html':a.slice(1))),contentType:a.endsWith('js')?'text/javascript':a==='/'?'text/html':'text/css'});
 if(a==='/about')return r.fulfill({json:{name:'OmniStereo-Studio',physical:true,catalog:false,motion:trial}});
 if(trial&&a.startsWith('/motion/'))return traceFixture(r,a);
 if(a==='/live'){
   await new Promise(x=>setTimeout(x,40));
   if(suspended)return r.fulfill({status:204});
   let m={frame:{id:frame++,epoch:98,crc},key:'k'+frame,tracking:{plane,stable:true},location_ms:33.52,loc_ok:true,loc_error:false,hw,confidence_layout:'axes_r4_q6_v11',
     accuracy_verified:false,cam,origin:'hardware',age_ms:31,held_ms:40,live:true,invalid:10.3,trusted:64.52,alert_ms:31,dt:.13,
     rates:{sensor:30,processed:30,faces:29,intact:30,counts:{missing:2}},sectors:[0,1,2,2,0]};
   if(useXYZ){
     m.frame.epoch=99;
     m.xyz8={version:1,slots:12792,valid:12792,crc:crc32(pts),raw_crc:crc,frame:m.frame.id};
   }
   let headers={};
   if(lead){
     assert.equal(url.searchParams.get('lead'),'1');
     const id=m.frame.id.toString(16).padStart(8,'0');
     m.key=id+'-'+id.padEnd(16,'0')+'-'+crc.toString(16).padStart(8,'0');
     const hinted=injection==='bad-hint'?'not-a-frame':injection==='other-hint'?
        m.key.replace(/-.{16}-/,'-ffffffffffffffff-'):m.key;
     if(injection!=='no-hint')headers={'X-OmniStereo-Frame':hinted};
   }
   if(injection==='expired')m.age_ms=260;
   if(injection==='wait')m.held_ms=5000;
   if(injection==='night')Object.assign(m,{dark:true,dim:true,luma:[2,3],nearest:{z_mm:212}});
   if(injection==='left-blocked'||injection==='right-blocked'){
     const left=injection==='left-blocked';
     Object.assign(m,{dark:false,dim:false,weak_eye:left?1:2,luma:left?[3,125]:[132,1],
       nearest:{z_mm:195},surface:{available:false,elapsed_ms:.04,reason:'poor_signal'}});
   }
   if(injection==='wrong-xyz')m.xyz8.frame--;
   if(poseCase)mockPose(m);
    if(dropout)m.solid={state:'live',frame:m.frame.id,initial:12,crc,
       box:{...mockReport().box,fresh:true,evidence:{lines:6,measured:[23,47,11]}}};
   const json=Buffer.from(JSON.stringify(m));
   const len=Buffer.alloc(4);len.writeUInt32LE(json.length);
   return r.fulfill({body:Buffer.concat(useXYZ?[len,json,raw,pts]:[len,json,raw]),headers,contentType:'application/octet-stream'});
 }
 if(bench)return benchMock(r,a);
 return r.fulfill({status:204});
}

const errors=[];
// Sending 2.25 MB per tick via Playwright request interception also sends
// a base64 copy through CDP. Use genuine loopback HTTP for motion trials,
// which deliberately cancel on expiry. Leave interception as a stress test.
assert(!(process.argv.includes('--intercept')&&process.argv.includes('--loopback')));
if(process.argv.includes('--loopback')||(trial&&!process.argv.includes('--intercept'))){
 const token=require('node:crypto').randomBytes(24).toString('hex');
 await ctx.setExtraHTTPHeaders({'X-Generated-Only':token});
 loopback=require('node:http').createServer((req,res)=>{
   if(req.headers.host!==host||req.headers['x-generated-only']!==token||
       !req.url.startsWith('/')||req.headers['transfer-encoding']||
       Number(req.headers['content-length']||0)!==0){
     res.writeHead(403);res.end();return;
   }
   const request={url:()=>'http://'+host+req.url,method:()=>req.method,
     headers:()=>req.headers,postData:()=>null};
   const fulfill=({body,contentType,status=200,headers={},json})=>{
     if(res.destroyed)return;
     const value=json===undefined?(body||Buffer.alloc(0)):Buffer.from(JSON.stringify(json));
     res.writeHead(status,{'Cache-Control':'no-store','Content-Length':value.length,
       'Content-Type':contentType||(json===undefined?'text/plain':'application/json'),
       'Cross-Origin-Resource-Policy':'same-origin',...headers});
     res.end(value);
   };
   fixture({request:()=>request,fulfill,abort:()=>res.destroy()}).catch(e=>{
     errors.push(e.message);res.destroy();
   });
 });
 await new Promise((resolve,reject)=>{
   loopback.once('error',reject);
   loopback.listen(0,'127.0.0.1',resolve);
 });
 host='127.0.0.1:'+loopback.address().port;
 await ctx.route(url=>url.host!==host,r=>r.abort());
}else await ctx.route('**/*',fixture);

const page=await ctx.newPage();
page.on('pageerror',e=>errors.push(e.message));
const target='http://'+host+'/?pipeline='+(pipeline?'1':'0')+'&lead='+Number(lead);
await page.goto(target);
await page.waitForFunction(()=>window.studioStatus?.().seen>0,{},{timeout:16500});
assert.equal((await page.evaluate(()=>studioStatus())).prefetch,pipeline);
assert.equal((await page.evaluate(()=>studioStatus())).lead,lead);
if(dropout){
 for(const cloud of [false,true]){
   if(cloud)await page.goto(target+'&cloud=1');
   await page.waitForFunction(()=>window.studioStatus?.().cube);
   await page.evaluate(()=>document.querySelector('[data-scene="xyz"]').click());
   await page.waitForFunction(()=>studioStatus().points>0&&studioStatus().renderID===studioStatus().id);
   for(const race of lead?[false,true]:[false]){
     // Sample at the following request, before another response or timer can
     // hide a stale readout. Keep fetch and CRC real for all image bodies.
     const {before,polled,cut,resumed,elapsed}=await page.evaluate(race=>new Promise((ok,fail)=>{
       const get=window.fetch, el=id=>document.getElementById(id);
       const state=()=>({
         s:studioStatus(),fields:['key','va','vb','vc','vd','position','range','uv','stamp'].map(id=>el(id).textContent),
         controls:['hold','chipCompare','pack','alignment'].map(id=>el(id).disabled),
         retained:el('sensorImage').classList.contains('past'),
         raw:el('sensorImage').getContext('2d').getImageData(80,80,1,1).data[0],
         frame:document.body.dataset.frame
       });
       let before,polled,cut,release,start,phase=0;
       const timer=setTimeout(()=>{window.fetch=get;release?.();fail(Error('no response at phase '+phase))},6000);
       window.fetch=async(url,options)=>{
         if(!url.startsWith('/live?'))return get(url,options);
         if(!phase){
           // When the next GET starts during decoding, wait for the packet
           // named by its 'after' parameter to become the current view.
           const key=new URL(url,location.href).searchParams.get('after');
           if(studioStatus().keys!==key)await new Promise(resolve=>setTimeout(resolve,15));
           if(studioStatus().keys!==key||!studioStatus().cube||studioStatus().age>95)
             return get(url,options);
           before=state();start=performance.now();phase=1;
           if(!race)return new Response(null,{status:204});
           const r=await get(url,options),body=await r.arrayBuffer();
           // A delayed real payload whose successor already knows the
           // stream was cut. Deliberately resolve even if aborted.
           return {ok:true,status:200,headers:r.headers,arrayBuffer:()=>new Promise(done=>{
             release=()=>done(body);
           })};
         }
         if(phase===1){
           polled=state();phase=2;
           const response=Response.json({live:false,origin:'hardware',fault:false});
           if(race){
             const read=response.json.bind(response);
             response.json=async()=>{
               const meta=await read();
               setTimeout(()=>{cut=state();release()},0);
               return meta;
             };
           }
           return response;
         }
         window.fetch=get;clearTimeout(timer);
         if(!cut)cut=state();
         if(!cut.s.source){
           el('hold').click();
           el('sensorImage').dispatchEvent(new MouseEvent('click',{clientX:200,clientY:180}));
         }
         ok({before,polled,cut,resumed:state(),elapsed:performance.now()-start});
         return get(url,options);
       };
     }),race);
     assert(before.s.cube&&before.s.id===polled.s.id&&polled.s.cube&&polled.s.points>0);
     assert(before.fields[1]==='290.0'&&polled.fields[1]==='290.0');
     assert(before.s.age+elapsed<210,'did not exercise withdrawal ahead of expiry');
     for(const {s,fields,controls,retained,raw,frame} of [cut,resumed]){
       assert(!s.source&&!s.id&&!s.crc&&!s.keys&&!s.cube&&!s.plane&&!s.pose&&!s.frozen&&
              !s.chipFrame&&!s.renderID&&!s.renderCRC&&!s.hasMetric&&s.points===0&&frame==='',
              JSON.stringify({s,frame,race,elapsed}));
       assert.equal(s.seen,before.s.seen);
       assert(fields.every(x=>x==='—')&&controls.every(Boolean));
       assert.equal(retained,!cloud);
       if(!cloud)assert(raw===before.raw&&raw>0);
     }
     await page.waitForFunction(id=>studioStatus().id>id&&studioStatus().cube,before.s.id);
     const recovered=await page.evaluate(()=>studioStatus());
     assert(recovered.points>0&&recovered.chipFrame===recovered.id&&recovered.renderID===recovered.id);
     assert.deepEqual(await page.evaluate(()=>['hold','chipCompare','pack','alignment']
        .map(k=>document.getElementById(k).disabled)),[false,false,false,false]);
     console.log('PASS explicit gap, no stale measurement, recovery',{cloud,race,elapsed});
   }
 }
 assert.deepEqual(errors,[]);
 return;
}
if(lead){
   assert((await page.evaluate(()=>studioStatus())).headerReads>0);
   injection='no-hint';
   await page.waitForFunction(n=>studioStatus().seen>=n+4,(await page.evaluate(()=>studioStatus())).seen);
   injection='';
}
injection='night';
// Read all five alerts in the same browser turn. Multiple CDP round trips
// can straddle expiry and unintentionally inspect the disconnected UI.
async function darkSample(side=''){
 const handle=await page.waitForFunction(which=>{
   const s=studioStatus(), read=id=>document.getElementById(id).textContent;
   if(s.poorLight!==true||!s.source||(which&&!read('reason').startsWith(which+'目偏暗')))return false;
   const zones=Array.from(document.querySelectorAll('#zones span'),z=>[z.dataset.raw,z.dataset.level]);
   return {s,zones,nearest:read('nearest'),state:read('state')};
 },side);
 const row=await handle.jsonValue();
 await handle.dispose();
 assert.deepEqual(row.zones,[['0','3'],['1','1'],['2','2'],['2','2'],['0','3']]);
 assert.equal(row.nearest,'未知');
 assert.equal(row.state,'光照不足');
 assert(row.s.poorLight&&!row.s.cube&&!row.s.plane&&!row.s.hasMetric);
}
await darkSample();
await page.click('[data-view="raw"]');
const sampleLuma=()=>page.evaluate(()=>{
 const ctx=document.querySelector('#sensorImage').getContext('2d');
 return [[80,84],[400,84],[80,324],[400,324]].map(([x,y])=>ctx.getImageData(x,y,1,1).data[0]);
});
const natural=await sampleLuma();
assert.deepEqual(natural,[0,1,2,3].map(i=>raw[(168*640+160)*7+i]));
await page.click('#darkView');
assert.deepEqual(await sampleLuma(),natural.map(y=>Math.round(Math.sqrt(255*y))));
assert.equal((await page.evaluate(()=>studioStatus())).crc,crc);
assert.equal(await page.locator('#nearest').innerText(),'未知');
if(loopback){
   suspended=true;
   await page.waitForFunction(()=>!studioStatus().source&&
      document.querySelector('#sensorImage').classList.contains('past'),null,{timeout:4500});
   assert.deepEqual(await sampleLuma(),natural);
   assert(!await page.isVisible('#darkView'));
   suspended=false;
   await page.waitForFunction(()=>studioStatus().poorLight&&studioStatus().source==='hardware');
   assert.equal(await page.locator('#darkView').getAttribute('aria-pressed'),'false');
   await page.click('#darkView');
}
await page.click('[data-view="depth"]');
assert(!await page.isVisible('#darkView'));
await page.click('[data-view="left"]');
await page.locator('#sensorImage').click();
assert.equal((await page.evaluate(()=>studioStatus())).frozen,false);
for(const [fault,which] of [['left-blocked','左'],['right-blocked','右']]){
   injection=fault;
   await darkSample(which);
}
injection='';
await page.waitForFunction(()=>studioStatus().poorLight===false&&studioStatus().plane);
assert(!await page.isVisible('#darkView'));
assert.equal(await page.locator('#zones span').nth(0).getAttribute('data-level'),'0');
console.log('PASS dark frame with live warning, no point readout, automatic recovery');
if(bench)await repeatButtons(page);
if(trial)await movement(page);
if(process.argv.includes('--pose')){
   poseCase='valid';
   await page.waitForFunction(()=>Number.isInteger(studioStatus().pose));
   for(const mode of ['focus','full','axis','photo','shape',...(useXYZ?['xyz']:[])]){
     await page.click('[data-scene="'+mode+'"]');
     const record=await page.evaluate(()=>{
       const s=studioStatus();
       return [s.mode,s.pose===s.id&&s.poseCRC===s.crc&&!s.cube&&!s.plane,
         ...['modelTitle','va','vb','vc','vd','range','position'].map(x=>document.getElementById(x).textContent)];
     });
     assert.deepEqual(record,[mode,true,'姿态跟随','—','—','—','—','—','—']);
   }
   for(const mode of ['stale','crc','old','illegal','eye','weak','flat','center']){
     const base=frame;
     poseCase=mode;
     await page.waitForFunction(v=>studioStatus().id>v,base);
     const v=await page.evaluate(()=>studioStatus());
     assert(!v.cube&&!v.plane&&v.pose===undefined,mode);
   }
   poseCase='valid';
   await page.waitForFunction(()=>Number.isInteger(studioStatus().pose));
   poseCase='';
   await page.waitForFunction(()=>studioStatus().plane&&studioStatus().pose===undefined);
   console.log('PASS pose-only overlay, no metric values, 8 invalid poses and recovery');
}
if(useXYZ){
 await page.click('[data-scene="xyz"]');
 const s=await page.evaluate(()=>studioStatus());
 assert(s.mode==='xyz'&&s.chipFrame===s.id&&s.chipCount===12792&&s.chipMax<=.126&&s.points>4000);
 assert(s.renderID===s.id&&s.renderCRC===s.crc&&!s.cloudOnly);
 assert(s.chipFilter&&s.chipSupport===9592&&s.points<=9592);
 await page.uncheck('#chipAxes');
 const all=await page.evaluate(()=>studioStatus());
 assert(all.chipCount===12792&&!all.chipFilter&&all.points>s.points);
 await page.check('#chipAxes');
 const again=await page.evaluate(()=>studioStatus());
 assert(again.chipFilter&&again.points===s.points);
 // Emulate a missing burst long enough to trigger the real expiry.
 // A valid later frame must use the original visual source without
 // retaining any of the expired points or its identifiers.
 async function restore(mode){
   const id=(await page.evaluate(()=>studioStatus())).id;
   suspended=true;
   await page.waitForFunction(()=>!studioStatus().source,{},{timeout:7500});
   const gone=await page.evaluate(()=>studioStatus());
   assert(!gone.chipFrame&&!gone.chipCount&&!gone.id&&gone.points===0&&
          gone.renderID===undefined&&gone.renderCRC===undefined);
   suspended=false;
   await page.waitForFunction(id=>studioStatus().id>id,id,{timeout:7500});
   const recovered=await page.evaluate(()=>studioStatus());
   assert.equal(recovered.mode,mode,'mode after expiry');
   assert.equal(recovered.chipFrame,recovered.id);
   assert.equal(recovered.chipCount,12792);
   if(mode==='xyz')assert(recovered.chipFilter&&recovered.points===s.points);
 }
 await restore('xyz');
 await page.click('[data-scene="full"]');
 const full=await page.evaluate(()=>studioStatus());
 assert(full.mode==='full'&&full.renderID===full.id&&full.renderCRC===full.crc&&full.points>0);
 await page.click('[data-scene="xyz"]');
 if(pipeline){
   for(const problem of ['wrong-xyz','expired','wait',...(lead?['other-hint','bad-hint']:[])]){
     const prior=await page.evaluate(()=>studioStatus());
     injection=problem;
     await page.waitForFunction(()=>!studioStatus().source,null,{timeout:4500});
     const gone=await page.evaluate(()=>studioStatus());
     assert(!gone.id&&!gone.chipFrame&&!gone.cube&&gone.points===0);
     if(problem==='wrong-xyz'||problem.endsWith('-hint'))assert(gone.verifyFailures>prior.verifyFailures);
     injection='';
     await page.waitForFunction(i=>studioStatus().id>i,prior.id,{timeout:4500});
   }
   console.log('PASS no stale or mismatched frame in prefetch');
 }
 await page.click('[data-scene="axis"]');
 await restore('axis');
 await page.click('[data-scene="xyz"]');
 console.log('PASS visual source after expiry');
 const fault=await page.evaluate(({cam})=>{
   const bytes=new Uint8Array(1599*64),raw=new Uint8Array(640*480*7);
   for(let i=0;i<bytes.length;i+=8)bytes[i]=255;
   const crc=LocatorProof.checksum(raw);
   const m={cam,frame:{id:1,epoch:99,crc},origin:'hardware',live:true,
      xyz8:{version:1,slots:12792,valid:0,frame:1,raw_crc:crc,crc:LocatorProof.checksum(bytes)}};
   const z=XYZSlots.inspect(m,raw,bytes);
   let n=0;
   for(const change of [
     ()=>m.xyz8.frame++,()=>{m.xyz8.frame--;m.frame.epoch=98},
     ()=>{m.frame.epoch=99;bytes[3]=1},()=>{m.xyz8.crc=LocatorProof.checksum(bytes)},
     ()=>{bytes[3]=0;m.xyz8.crc=LocatorProof.checksum(bytes);raw[9*7+5]=1;raw[9*7+6]=2}
   ]){change();try{XYZSlots.inspect(m,raw,bytes)}catch{n++}}
   return {n,count:z.count};
 },{cam});
 assert.equal(fault.n,5);
 assert.equal(fault.count,0);
 console.log('PASS browser hardware samples',s.chipCount,s.chipMax,s.points,fault);
}else{
 assert(!await page.isVisible('[data-scene="xyz"]'));
 assert(!await page.isVisible('#chipFilter'));
}
const result=await page.evaluate(({cam,plane,hw,crc,useXYZ})=>{
 const raw=new Uint8Array(640*480*7);
 for(let r=0;r<480;r++)for(let c=0;c<640;c++){
   const k=(r*640+c)*7;
   for(let o=0;o<2;o++)raw[k+o]=raw[k+o+2]=(c+o*30>175&&c+o*30<465&&r>151&&r<329)?42+((c+o*30)%55<1)*47:113+Math.floor(c*.05+r*.09);
   const q=raw[k]<102?30:11;raw[k+4]=(q&3)<<6;raw[k+5]=q>>2;raw[k+6]=useXYZ&&r<120?194:195;
 }
 const m={cam,origin:'hardware',live:true,accuracy_verified:false,frame:{id:1,crc},
   loc_ok:true,hw,confidence_layout:'axes_r4_q6_v11'};
 const p=window.LocatorProof;
 const a=p.inspect({m,plane,raw});
 const chipFree=p.inspect({m:{...m,hw:null},plane,raw});
 const patchFree=p.inspect({m,raw});
 const outside=p.inspect({m:{...m,hw:{...hw,x_mm:188}},plane,raw});
 let caught=0;
 for(const f of [()=>p.inspect({m:{...m,origin:'archive'},plane,raw}),
                  ()=>p.inspect({m,raw,box:{fresh:true}}),
                  ()=>{raw[6]^=1;return p.inspect({m,plane,raw})}]){
   try{f()}catch{caught++}
 }
 return {chip:a.chip,face:a.center,test:a.measured,noChip:chipFree.chip===null,
        noPatch:patchFree.center===null,miss:outside.both.some(x=>x<0),caught};
},{cam,plane,hw,crc,useXYZ});
assert.deepEqual(result.chip,[[260,215],[230,215]]);
assert.deepEqual(result.face,[[320,240],[290,240]]);
assert.equal(result.test.n,169);
assert.equal(result.test.median,0);
assert.equal(result.test.code,1920);
assert(result.noChip&&result.noPatch&&result.miss&&result.caught===3);
for(const [width,height] of [[1440,900],[1280,720],[1024,768],[390,844]]){
 await page.setViewportSize({width,height});await page.waitForTimeout(200);
 if(useXYZ){
    const over=await page.evaluate(()=>{
      const t=document.getElementById('spaceButtons'),r=t.getBoundingClientRect(),p=t.parentElement.getBoundingClientRect();
      return Math.max(r.right-p.right,p.left-r.left,document.documentElement.scrollWidth-window.innerWidth);
    });
    assert(over<3, 'toolbar width '+width+' overflow '+over);
 }
 await page.click('#pack');
 await page.waitForSelector('.packing[data-result="withheld"]');
 await page.evaluate(()=>{
   const sample=PackBench.panel({source:'合成数据 · 演示',dims:[336.2,214.9,155.3]});
   document.querySelector('.packing').replaceWith(sample);
 });
 const fit=page.locator('.packing');
 assert.equal(await fit.getAttribute('data-result'),'B');
 const overflow=await fit.evaluate(p=>[p.scrollWidth-p.clientWidth,
   document.getElementById('sheet').scrollWidth-document.getElementById('sheet').clientWidth]);
 assert(overflow.every(v=>v<3),'packing overflow '+JSON.stringify(overflow));
 if(process.argv.includes('--local-fixture')&&width===1440){
   await page.locator('#sheet').screenshot({path:path.resolve(h,'../../../.sim_out/v11/packing_fixture.png')});
 }
 await page.locator('[data-slot="A"]').click();
 assert.equal(await fit.getAttribute('data-result'),'B');
 const pad=page.getByLabel('每面缓冲毫米');
 await pad.fill('50');
 assert.equal(await fit.getAttribute('data-result'),'C');
 await pad.fill('100');
 assert.equal(await fit.getAttribute('data-result'),'none');
 await pad.fill('');
 assert.equal(await fit.getAttribute('data-result'),'invalid');
 assert.equal(await page.locator('.packChoice').count(),0);
 await page.locator('.packControls button').click();
 assert.equal(await fit.getAttribute('data-result'),'B');
 await page.keyboard.press('Escape');
 await page.waitForFunction(()=>!document.querySelector('.packing'));
 await page.click('#chipCompare');
 await page.waitForSelector('#sheet .locationProof',{timeout:3500});
 const r=await page.evaluate(()=>{
  const p=document.querySelector('.locationProof'),d=document.getElementById('sheet');
  return {width:document.documentElement.scrollWidth,body:d.scrollWidth-d.clientWidth,proof:p.scrollWidth-p.clientWidth,
          labels:p.querySelector('.seed').textContent,views:p.querySelectorAll('canvas').length};
 });
 console.log(width,r);
 assert(r.width<=width+2&&r.body<2&&r.proof<2&&r.views===2&&r.labels.includes('260.0'));
 if(process.argv.includes('--local-fixture')&&width===1440){
    await page.evaluate(()=>{document.getElementById('sheetTitle').textContent='合成图验证 · 定位对照'});
    await page.locator('#sheet').screenshot({path:path.resolve(h,'../../../.sim_out/v11/proof_fixture.png')});
 }
 await page.keyboard.press('Escape');
 await page.waitForFunction(()=>!document.querySelector('.locationProof'));
}
assert.deepEqual(errors,[]);
console.log('PASS projection, missing observations, CRC and four window sizes');
}finally{
 if(loopback){loopback.close();loopback.closeAllConnections()}
 await b.close();
}
})().catch(e=>{console.error(e);process.exitCode=1});
