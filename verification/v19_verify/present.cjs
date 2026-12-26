// Local, headless client. Count unique verified wire exposures sampled at
// animation frames. No desktop automation, local storage, video or screenshots.
'use strict';
const assert = require('node:assert/strict');
const { createHash } = require('node:crypto');
const fs = require('node:fs'), path = require('node:path');
const port = Number(process.argv[2]), seconds = Number(process.argv[3]);
const args = process.argv.slice(4);
const worker = args[0] === '--worker';
const lead = args[0] === '--lead';
const pipeline = args[0] === '--pipeline'||lead;
const views = worker || pipeline ? args.slice(1) : args;
const base = 'http://127.0.0.1:' + port;
assert(Number.isInteger(port) && port >= 1024 && port < 65536);
assert(Number.isInteger(seconds) && seconds >= 10 && seconds <= 900);
const scenes=['xyz','full'];
assert(views.length && views.every(v => ['left','right','depth','disp','raw',...scenes,
  'depth-xyz','depth-full'].includes(v)));
const directory = path.resolve(__dirname, '../../.sim_out/v19');
const file = 'browser_' + new Date().toISOString().replace(/[-.:TZ]/g,'')+'.json';
const draft = 'diagnostic_'+file;
const managed = process.env.PG200_CLIENT_GATE==='1';

function describe(trace) {
  let min=Infinity, gap=0, skips=0, bursts=0, dup=0, start=0;
  const { times, ids, duration } = trace;
  const set=new Set();
  for (let i=0; i<times.length; i++) {
    gap=Math.max(gap,times[i]-(times[i-1]||0));
    if (set.has(ids[i])) dup++;
    set.add(ids[i]);
    if (i) {
      const step=(ids[i]-ids[i-1])>>>0;
      if(step>1 && step<0x80000000) skips+=step-1;
      else if(step!==1) bursts++;
    }
  }
  gap=Math.max(gap,duration-(times.at(-1)||0));
  // Every complete half-open window. Losses at either edge count.
  const ns=times.map(v=>Math.round(1e6*v)), width=10000000000;
  while(start<ns.length && ns[start]<width)start++;
  min=start;
  for(let i=0;i<ns.length && ns[i]+width<duration*1e6;i++){
    while(start<ns.length && ns[start]<=ns[i]+width)start++;
    min=Math.min(min,start-i-1);
  }
  return {view:trace.view, fps:+(set.size*1000/duration).toFixed(3), frames:set.size,
    min10:min, skips, gap_ms:+gap.toFixed(1), dup, reversed:bursts,
    refresh_hz:+(trace.raf*1000/duration).toFixed(2), received:trace.decoded,
    client_draws:trace.draws, stale:trace.stale, thread:trace.thread,
    mismatched:trace.mismatched, verify_errors:trace.errors};
}

(async()=>{
  // Wait for the parent to establish process ownership before Playwright
  // can create a browser. EOF without permission is a hard failure.
  if(managed){
    let signal='';
    for await(const chunk of process.stdin){
      signal+=chunk.toString('ascii');assert(signal.length<=3);
    }
    assert.equal(signal,'GO\n');
  }
  const entered=performance.now();
  const step=name=>console.log('client-step',name,Math.round(performance.now()-entered));
  async function close(kind,action){
    let blocked=false;
    const timer=setTimeout(()=>{
      blocked=true;step(kind+'blocked');
      // Only the supervised client may exit early. The owning job reaps
      // its browser tree. Direct CLI callers still await Playwright.
      if(managed)process.exit(74);
    },8000);
    try{await action();assert(!blocked)}
    catch(error){step(kind+'failed');throw error}
    finally{clearTimeout(timer)}
  }
  step('start');
  const { chromium } = require('playwright');
  const browser=await chromium.launch({channel:'msedge',headless:true,
    args:['--disable-background-networking','--disable-component-update','--no-first-run',
          '--disable-background-mode','--no-default-browser-check']});
  const report={mode:'isolated-headless-animation-frame',images:false,views:[],scriptErrors:0};
  let page;
  try{
    page=await browser.newPage({viewport:{width:1536,height:900},deviceScaleFactor:1,locale:'zh-CN'});
    step('launched');
    page.on('pageerror',()=>{report.scriptErrors++});
    const deadline=Date.now()+70000;
    for(;;){
      try {
        const r=await page.request.get(base+'/about',{headers:{'X-OmniStereo':'studio-v11'},timeout:800});
        const d=await r.json();
        assert(d.name==='OmniStereo-Studio' && d.physical && !d.catalog);
        break;
      } catch(e) {
        if(Date.now()>deadline)throw e;
        await new Promise(done=>setTimeout(done,350));
      }
    }
    step('connected');
    let activeLayout=null;
    for(const view of views) {
      const standalone=scenes.includes(view), image=view.startsWith('depth-')?'depth':view;
      const scene=standalone?view:view.startsWith('depth-')?view.slice(6):'focus';
      if(activeLayout!==standalone){
        const setting=worker?'verify=worker':pipeline?'pipeline=1&lead='+Number(lead):'pipeline=0';
        await page.goto(base+'/?'+setting+(standalone?'&cloud=1':''),{waitUntil:'domcontentloaded'});
        await page.waitForFunction(()=>window.studioStatus?.().source==='hardware',null,{timeout:18000});
        step('first');
        activeLayout=standalone;
      }
      if(!standalone)await page.locator('[data-view="'+image+'"]').click();
      await page.locator('[data-scene="'+scene+'"]').click();
      step('measuring');
      const sample=await page.evaluate(async([duration,view,standalone,image,scene])=>{
        const next=()=>new Promise(done=>requestAnimationFrame(()=>done(performance.now())));
        async function sync(){
          const rows=[];
          for(let i=0;i<8;i++){
            const a=performance.now();
            const r=await fetch('/bench-clock',{cache:'no-store',headers:{'X-OmniStereo':'studio-v11'}});
            if(!r.ok)throw Error('missing trial clock');
            const {qpc,session}=await r.json();
            rows.push([a,performance.now(),qpc,session]);
          }
          return rows;
        }
        const before=await sync();
        const ready=performance.now();
        let t=await next();
        while(t-ready<1200)t=await next();
        let first=window.studioStatus(), last=first.id, current=first;
        const out={view,duration,raf:0,ids:[],models:[],poses:[],times:[],keys:[],stale:0,mismatched:0,
          thread:first.threaded,pipeline:first.prefetch,lead:first.lead,client:[],start:t,before};
        const start=t;
        if(scene!=='focus')out.cloud={scene,standalone,draws:[]};
        let lastHealthy=t;
        while((t=await next())-start<duration){
          out.raf++;
          current=window.studioStatus();
          if(t-lastHealthy>2000){
            // A quiet camera may recover. A gone server cannot. Do not spend
            // the rest of a ten minute test polling a process that exited.
            const pulse=await fetch('/bench-clock',{cache:'no-store',
              headers:{'X-OmniStereo':'studio-v11'},signal:AbortSignal.timeout(3000)});
            if(!pulse.ok||(await pulse.json()).session!==before[0][3])throw Error('lost server');
            lastHealthy=t;
            continue;
          }
          if(current.source!=='hardware'||(!standalone&&current.view!==image)||current.frozen||current.snapshot||
             current.archive||current.hidden||current.age>=250||!Number.isInteger(current.id)){
            out.stale++;continue;
          }
          if (current.chipFrame!==current.id||current.epoch!==99||
              parseInt(current.keys.slice(0,8),16)!==current.id) {
            out.mismatched++;continue;
          }
          if(last===current.id)continue;
          if(out.cloud){
            if(current.mode!==scene||current.cloudOnly!==standalone||
               current.renderID!==current.id||current.renderCRC!==current.crc||
               !Number.isInteger(current.points)||current.points<0||
               (scene==='xyz'&&(!current.chipFilter||current.points>current.chipSupport))){
              out.mismatched++;continue;
            }
            out.cloud.draws.push([current.id,current.points,scene==='xyz'?current.chipSupport:null]);
          }
          lastHealthy=t;
          if(!current.threaded)out.client.push(current.lastFrameTimes);
          if(current.cube)out.models.push(current.id);
          if(current.pose!==undefined){
            if(current.pose!==current.id||current.poseCRC!==current.crc||current.cube||current.plane)
              out.mismatched++;
            out.poses.push(current.id);
          }
          out.times.push(t-start); out.ids.push(current.id); out.keys.push(current.keys);last=current.id;
        }
        out.elapsed=t-start;
        out.decoded=current.seen-first.seen;
        out.draws=current.rendered-first.rendered;
        out.headerReads=current.headerReads-first.headerReads;
        out.errors=current.verifyFailures-first.verifyFailures;
        out.after=await sync();
        return out;
      },[seconds*1000,view,standalone,image,scene]);
      assert(sample.view===view&&sample.duration===seconds*1000&&Number.isFinite(sample.elapsed)&&
        sample.elapsed>=sample.duration&&sample.before.length===8&&sample.after.length===8);
      const summary=describe(sample);
      assert.equal(summary.thread, worker);
      assert.equal(sample.pipeline,pipeline);
      assert.equal(sample.lead,lead);
      assert(lead?sample.headerReads>0:sample.headerReads===0);
      console.log(JSON.stringify(summary));
      report.views.push({summary,trace:sample});
      step('finished');
    }
    assert.equal(report.views.length,views.length);
    // This envelope is not a verify_chain input, even if manually renamed.
    const data=JSON.stringify({qualified:false,images:false,seconds,views,report});
    fs.mkdirSync(directory,{recursive:true});
    fs.writeFileSync(path.join(directory,draft),data,{flag:'wx'});
    console.log('client-draft',draft,createHash('sha256').update(data).digest('hex'));
    step('captured');
  } finally {
    step('closing');
    try{
      if(page&&!page.isClosed())await close('page',()=>page.close({runBeforeUnload:false}));
      step('detached');
    }finally{
      await close('browser',()=>browser.close());
    }
    step('closed');
  }
  assert(report.scriptErrors===0 && report.views.every(({summary:s})=>
    s.frames>0&&!s.dup&&!s.reversed&&!s.mismatched&&!s.verify_errors));
  // In a managed run only the parent can publish after observing exit 0.
  if(!managed){
    fs.writeFileSync(path.join(directory,file),JSON.stringify(report),{flag:'wx'});
    fs.unlinkSync(path.join(directory,draft));
  }
  console.log(file);
})().catch(()=>{console.error('client rejected');process.exitCode=1});
