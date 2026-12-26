// Offline lifecycle harness. Only the explicit 'edge' mode opens a real
// headless about:blank tab. No station, socket, camera data or release.
'use strict';
const fs=require('node:fs'),path=require('node:path'),vm=require('node:vm');
const { EventEmitter }=require('node:events');
const events=require('node:diagnostics_channel').channel('child_process');
const [folder,mode]=process.argv.slice(2);
if(process.env.PG200_CLIENT_GATE!=='1'||!path.basename(folder).startsWith('pg200-exit-test-')||
   path.dirname(fs.realpathSync.native(folder))!==fs.realpathSync.native(require('node:os').tmpdir()))
  throw Error('isolated test directory required');
const pending=()=>new Promise(()=>{});
const page={
  on(){},isClosed:()=>false,
  close:async()=>mode==='page'?pending():null,
  request:{get:async()=>({json:async()=>({name:'OmniStereo-Studio',physical:true,catalog:false})})},
  goto:async()=>{},waitForFunction:async()=>{},locator:()=>({click:async()=>{}}),
  async evaluate(_, [duration,view]){
    if(mode==='short')duration-=1000;
    return {duration,view,start:1600,elapsed:duration+(mode==='early'?-1:1),
      before:Array(8).fill([1,2,3,4]),after:Array(8).fill([1601+duration,1602+duration,3,4]),
      thread:false,pipeline:true,lead:true,headerReads:1,raf:3,ids:[50,51],times:[22,44],
      stale:0,mismatched:0,errors:0,decoded:2,draws:2};
  }
};
const root=Object.assign(new EventEmitter(),{spawnfile:'msedge.exe',
  spawnargs:['--remote-debugging-pipe'],killed:mode==='killed'});
const browser=Object.assign(new EventEmitter(),{
  newPage:async()=>page,
  async close(){
    if(mode==='browser'||mode==='deadline')return pending();
    if(mode==='rejected')throw Error('private text must never be logged');
    this.emit('disconnected');
    if(mode==='exitwait')return pending();
    if(mode==='slow')await new Promise(resolve=>setTimeout(resolve,70));
    const code=mode==='nonzero'?1:0, signal=mode==='signal'?'SIGKILL':null;
    root.emit('exit',code,signal);
    if(mode==='drainwait')return pending();
    root.emit('close',code,signal);
    if(mode==='cleanupwait')return pending();
  }
});
async function launch(options){
  if(mode==='edge'){
    // Exercise Playwright/OS lifecycle only. Stub all measurement telemetry
    // and constrain writes to the throwaway fixture, never an actual trial.
    const b=await require('playwright').chromium.launch(options);
    const open=b.newPage.bind(b);
    b.newPage=async opts=>{
      const tab=await open(opts);
      return {...page,on:tab.on.bind(tab),isClosed:()=>tab.isClosed(),close:opts=>tab.close(opts),
        goto:()=>tab.setContent('<canvas width="640" height="480"></canvas>'),
        async evaluate(fn,args){
          await tab.evaluate(ms=>new Promise(resolve=>{
            const g=document.querySelector('canvas').getContext('2d'), start=performance.now();
            function tick(t){
              g.fillRect(0,0,640,480);
              if(t-start>=ms)resolve();else requestAnimationFrame(tick);
            }
            requestAnimationFrame(tick);
          }),args[0]);
          return page.evaluate(fn,args);
        }};
    };
    return b;
  }
  if(mode!=='missing'){
    events.publish({process:root});
    root.emit('spawn');
    if(mode==='premature')root.emit('exit',0,null);
  }
  return browser;
}
const entry=path.join(__dirname,'present.cjs');
process.argv=[process.execPath,entry,'18719','12','--lead','depth-xyz'];
vm.runInNewContext(fs.readFileSync(entry,'utf-8'),{
  process,console,clearTimeout,performance,
  __dirname:path.resolve(folder,'verification/v19_verify'),
  require(name){
    if(name==='playwright')return {chromium:{launch}};
    if(!['node:assert/strict','node:fs','node:path','node:crypto','node:diagnostics_channel'].includes(name))
      throw Error('unexpected module');
    return require(name);
  },
  setTimeout:(fn,ms)=>setTimeout(fn,['deadline','edge'].includes(mode)?ms:
    ms===8000?30:ms===20000?200:ms)
},{filename:entry});
