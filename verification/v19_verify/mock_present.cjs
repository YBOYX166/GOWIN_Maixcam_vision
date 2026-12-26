// Offline harness for present.cjs. No browser package, HTML or socket.
'use strict';
const fs=require('node:fs'),path=require('node:path'),vm=require('node:vm');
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
const browser={
  newPage:async()=>page,
  async close(){
    if(mode==='browser'||mode==='deadline')return pending();
    if(mode==='rejected')throw Error('private text must never be logged');
  }
};
const entry=path.join(__dirname,'present.cjs');
process.argv=[process.execPath,entry,'18719','12','--lead','depth-xyz'];
vm.runInNewContext(fs.readFileSync(entry,'utf-8'),{
  process,console,clearTimeout,performance,
  __dirname:path.resolve(folder,'verification/v19_verify'),
  require(name){
    if(name==='playwright')return {chromium:{launch:async()=>browser}};
    if(!['node:assert/strict','node:fs','node:path','node:crypto'].includes(name))
      throw Error('unexpected module');
    return require(name);
  },
  setTimeout:(fn,ms)=>setTimeout(fn,ms===8000&&mode!=='deadline'?30:ms)
},{filename:entry});
