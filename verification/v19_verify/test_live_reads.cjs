// Exercise production reader, scheduler and expiry functions without a GUI
// or sockets. The transport intentionally ignores AbortController signals.
'use strict';
const fs=require('node:fs'), vm=require('node:vm'), path=require('node:path');
const assert=require('node:assert/strict');
const source=fs.readFileSync(path.join(__dirname,'../../software/host_pc/geometry_v11/studio/studio.js'),'utf8');
function code(a,b){
  const i=source.indexOf(a), j=source.indexOf(b,i+1);
  assert(i>=0&&j>i,'missing production reader section');
  return source.slice(i,j);
}
const script=new vm.Script([
  "'use strict';",
  "let archive=false, cloud=false, snapshot=false, frozen=false, shown=null, last='', client={physical:true};",
  code('let generation=', 'const canvas='),
  code('const headers=', 'const colors='),
  code('function offline(', 'function freeze('),
  code('function currentLive(', 'setInterval(()=>'),
  'function show(packet){shown=packet; displayed.push(packet.m.frame.id)}',
  'function clear(){shown=null}',
  'globalThis.api={tick,transport,pause(){frozen=true;newContext()},resume(){frozen=false},',
  '  state:()=>({shown:shown?.m.frame?.id,last,seen,generation,verifyFailures,pending:ctrl.size,headerReads})};'
].join('\n'));

const flush=()=>new Promise(done=>setImmediate(done));
function deferred(){
  let resolve,reject;
  const promise=new Promise((yes,no)=>{resolve=yes;reject=no});
  return {resolve,reject,promise};
}
function key(id){
  return id.toString(16).padStart(8,'0')+'-0000000000000001-0000002a';
}
function packet(id,age_ms=6){
  return {raw:true,m:{live:true,origin:'hardware',key:key(id),held_ms:0,age_ms,
    frame:{id,crc:42,epoch:99},tracking:{stable:false}}};
}
function fixture(query='pipeline=1'){
  const jobs=new Map(),requests=[],displayed=[],decoded=[];
  let now=1000, id=0;
  function later(fn,delay,...args){
    jobs.set(++id,{fn,args,time:now+delay});
    return id;
  }
  async function advance(ms=0){
    const end=now+ms;
    for(let limit=0;limit<80;limit++){
      await flush();
      const next=[...jobs].sort((a,b)=>a[1].time-b[1].time)[0];
      if(!next||next[1].time>end){now=end;return}
      const [n,task]=next;
      now=task.time;
      jobs.delete(n);
      task.fn(...task.args);
    }
    throw Error('runaway polling');
  }
  function fetch(url,options){
    const head=deferred(), body=deferred();
    requests.push({
      url,signal:options.signal,body,
      header(hint=null){
        head.resolve({ok:true,status:200,arrayBuffer:()=>body.promise,
          headers:{get:k=>k==='content-type'?'application/octet-stream':hint}});
      },
      frame(p){this.header();body.resolve(p)},
      empty(){head.resolve({ok:true,status:204})},
      reset(){head.resolve({ok:true,status:200,headers:{get:()=> 'application/json'},
        json:async()=>({live:false,origin:'hardware'})})},
      error(){head.reject(new TypeError('disconnected'))}
    });
    return head.promise;
  }
  const ctx=vm.createContext({
    displayed,fetch,AbortController,DOMException,setTimeout:later,clearTimeout:k=>jobs.delete(k),
    performance:{now:()=>now},config:new URLSearchParams(query),
    document:{hidden:false},canvas:{classList:{contains:()=>false}},
    $:()=>({open:false}),set(){},status(){},
    FramePacket:{decode(p,advance){
      decoded.push(p.m.frame.id);
      if(advance)advance(p.m);
      if(p.bad)throw Error('rejected payload');
      return p;
    }}
  });
  script.runInContext(ctx);
  void ctx.api.tick();
  return {...ctx.api,requests,advance,displayed,decoded};
}

async function hung(stage){
  const f=fixture(),r=f.requests;
  if(stage==='body')r[0].header();
  await f.advance(stage==='body'?219:304);
  assert.equal(r.length,2);
  assert(r[0].signal.aborted);
  assert.equal(f.transport[stage+'Timeouts'],1);
  assert.equal(f.state().pending,1);
  r[1].frame(packet(23));
  await f.advance();
  r[0].frame(packet(22)); // Delivery even though the request was revoked.
  await f.advance();
  assert.deepEqual(f.decoded,[23]);
  assert.deepEqual(f.displayed,[23]);
  assert.equal(f.state().last,key(23));
  assert.equal(r.length,3);
}
async function withdrawal(){
  const f=fixture(),r=f.requests;
  r[0].frame(packet(0));
  await f.advance();
  r[1].empty();
  await f.advance();
  assert.equal(f.transport.empty,1);
  assert.equal(f.state().shown,0);
  r[2].header();
  await f.advance(212);
  assert.equal(f.state().shown,undefined);
  assert.equal(f.transport.withdrawn,1);
  assert(r[2].signal.aborted);
  await f.advance(6);
  assert(r[3].url.endsWith('after='));
  r[3].frame(packet(5));
  r[2].body.resolve(packet(2));
  await f.advance();
  assert.deepEqual(f.displayed,[0,5]);
  r[4].reset();
  await f.advance();
  assert.equal(f.transport.resets,1);
  assert.equal(f.state().shown,undefined);
  assert.equal(f.state().pending,0);
  await f.advance(13);
  assert.equal(r.length,6);
}
async function leadReset(){
  const f=fixture('pipeline=1&lead=1'),r=f.requests;
  r[0].header(key(3));
  await f.advance();
  assert.equal(f.state().headerReads,1);
  assert(r[1].url.includes('after='+key(3)));
  r[1].reset();
  await f.advance();
  assert(r[0].signal.aborted);
  r[0].body.resolve(packet(3));
  await f.advance(6);
  assert.deepEqual(f.decoded,[]);
  assert.deepEqual(f.displayed,[]);
  assert.equal(r.length,3);
  r[2].header(key(4));
  await f.advance();
  r[2].body.resolve(packet(5)); // A valid-looking frame with the wrong hint.
  await f.advance();
  assert.equal(f.state().verifyFailures,1);
  assert(r[3].signal.aborted);
  assert.deepEqual(f.displayed,[]);
}
async function ordinaryPrefetch(){
  const f=fixture(),r=f.requests;
  r[0].frame({...packet(18),bad:true});
  await f.advance();
  assert.equal(f.state().verifyFailures,1);
  assert.equal(r.length,2);
  assert(r[1].signal.aborted);
  r[1].frame(packet(19));
  await f.advance(86);
  assert.deepEqual(f.decoded,[18]);
  assert.deepEqual(f.displayed,[]);
  r[2].frame(packet(20,230));
  await f.advance();
  assert.equal(f.transport.discarded,1);
  assert(r[3].signal.aborted);
  assert.deepEqual(f.displayed,[]);
  r[4].frame(packet(21));
  await f.advance();
  assert.deepEqual(f.displayed,[21]);
}
async function freeze(){
  const f=fixture('pipeline=0'),r=f.requests;
  r[0].frame(packet(27));
  await f.advance();
  r[1].header();
  await f.advance();
  f.pause();
  r[1].body.resolve(packet(28));
  await f.advance(500);
  assert(r[1].signal.aborted);
  assert.equal(r.length,2);
  assert.equal(f.state().pending,0);
  assert.deepEqual(f.displayed,[27]);
  f.resume();
  await f.advance(121);
  r[2].error();
  await f.advance(86);
  assert.equal(f.transport.failed,1);
  r[3].frame(packet(48));
  await f.advance();
  assert.deepEqual(f.decoded,[27,48]);
  assert.equal(f.state().seen,2);
}
(async()=>{
  await hung('header');await hung('body');await withdrawal();
  await leadReset();await ordinaryPrefetch();await freeze();
  console.log('PASS live reads: header/body stall, 204 and expiry, explicit reset, lead order, integrity failure, freeze');
})().catch(error=>{console.error(error);process.exitCode=1});
